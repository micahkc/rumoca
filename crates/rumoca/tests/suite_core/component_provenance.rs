//! `flat::Model::component_provenance`: the class each component instance was
//! instantiated from, where it came from, whether extends/redeclare changed it,
//! and its parameters evaluated exactly (DynaCert recognizes spec blocks by it).

use rumoca::Compiler;
use rumoca_ir_flat::{ComponentProvenance, ProvenanceValue};

const SOURCE: &str = r#"package Lib
  type Signal = enumeration(Nominal, Sine);
  block Bound
    parameter Real limit;
    parameter String id;
    input Real u;
    output Real margin;
  equation
    margin = limit - u;
  end Bound;
  block Peak
    parameter Real bound;
    parameter Signal signal = Signal.Nominal;
    parameter Real freqHz = 1;
    output Real y;
  equation
    y = 0;
  end Peak;
end Lib;
block MyBound
  extends Lib.Bound;
end MyBound;
model Holder
  replaceable Lib.Bound g(limit = 1, id = "h");
equation
  g.u = 0;
end Holder;
model Root
  parameter Real m = 2;
  Lib.Bound e(limit = 0.12/m, id = "R-1");
  Lib.Peak w[2](bound = {0.1, 0.2}, each signal = Lib.Signal.Sine);
  MyBound e2(limit = 0.3, id = "R-2");
  Holder h(redeclare MyBound g(limit = 2, id = "r"));
  Real x(start = 0, fixed = true);
equation
  der(x) = -x + w[1].y + w[2].y;
  e.u = x;
  e2.u = x;
end Root;
"#;

fn provenance() -> Vec<ComponentProvenance> {
    Compiler::new()
        .model("Root")
        .compile_str(SOURCE, "Root.mo")
        .expect("compile provenance model")
        .flat
        .component_provenance
}

fn component<'a>(all: &'a [ComponentProvenance], path: &str) -> &'a ComponentProvenance {
    all.iter()
        .find(|c| c.path == path)
        .unwrap_or_else(|| panic!("no provenance for {path}: {all:#?}"))
}

fn value<'a>(c: &'a ComponentProvenance, name: &str) -> &'a ProvenanceValue {
    c.parameters
        .iter()
        .find(|p| p.name == name)
        .and_then(|p| p.value.as_ref())
        .unwrap_or_else(|| panic!("no value for {}.{name}: {c:#?}", c.path))
}

fn rational(text: &str) -> ProvenanceValue {
    ProvenanceValue::Rational {
        value: text.to_string(),
    }
}

#[test]
fn library_instance_has_exact_class_and_parameter_values() {
    let all = provenance();
    let e = component(&all, "e");
    assert_eq!(e.class_name.as_deref(), Some("Lib.Bound"));
    assert_eq!(e.declared_class.as_deref(), Some("Lib.Bound"));
    assert_eq!(e.top_package.as_deref(), Some("Lib"));
    assert_eq!(e.class_file.as_deref(), Some("Root.mo"));
    assert!(!e.modified_class && !e.redeclared && e.extends.is_empty());
    // 0.12/m with m = 2: exact, not 0.06 as a float
    assert_eq!(value(e, "limit"), &rational("3/50"));
    assert_eq!(
        value(e, "id"),
        &ProvenanceValue::String {
            value: "R-1".to_string()
        }
    );
    let names: Vec<_> = e.modifiers.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(names, ["limit", "id"]);
    assert_eq!(e.modifiers[0].text.as_deref(), Some("limit = 0.12/m"));
}

#[test]
fn array_of_instances_gets_one_record_per_element() {
    let all = provenance();
    assert_eq!(value(component(&all, "w[1]"), "bound"), &rational("1/10"));
    assert_eq!(value(component(&all, "w[2]"), "bound"), &rational("1/5"));
    let w1 = component(&all, "w[1]");
    assert_eq!(
        value(w1, "signal"),
        &ProvenanceValue::Enumeration {
            value: "Lib.Signal.Sine".to_string(),
            ordinal: 2
        }
    );
    // an Integer literal bound to a Real parameter is a rational
    assert_eq!(value(w1, "freqHz"), &rational("1"));
    let each = w1
        .modifiers
        .iter()
        .find(|m| m.name == "signal")
        .expect("signal modifier");
    assert!(each.each);
    assert_eq!(
        w1.modifiers
            .iter()
            .find(|m| m.name == "bound")
            .and_then(|m| m.text.as_deref()),
        Some("bound = {0.1, 0.2}")
    );
}

#[test]
fn extends_and_redeclare_are_reported() {
    let all = provenance();
    let e2 = component(&all, "e2");
    assert_eq!(e2.class_name.as_deref(), Some("MyBound"));
    assert_eq!(e2.extends, ["Lib.Bound"]);
    assert!(e2.modified_class && !e2.redeclared);

    let g = component(&all, "h.g");
    assert_eq!(g.class_name.as_deref(), Some("MyBound"));
    assert_eq!(g.declared_class.as_deref(), Some("Lib.Bound"));
    assert!(g.redeclared && g.modified_class);
    // effective values come from the redeclaration
    assert_eq!(value(g, "limit"), &rational("2"));

    let h = component(&all, "h");
    assert!(h.redeclare_modifiers && h.modified_class);
}
