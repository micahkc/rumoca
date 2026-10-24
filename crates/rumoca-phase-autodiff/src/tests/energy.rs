//! The energy balance expansion (energy balance proposal): its generated text and one test
//! per refusal-set row.

use super::{expand, refuse};
use crate::{Rule, may_expand};

const DAMPED: &str = r#"
model Damped
  parameter Real b = 0.1;
  Real x(start = 1, fixed = true);
  Real v(start = 0, fixed = true);
equation
  der(x) = v;
  der(v) = -x - b * v;
  annotation(experiment(StopTime = 1),
    __rumoca(Energy(stored = 0.5 * (x ^ 2 + v ^ 2), dissipation = b * v ^ 2)));
end Damped;
"#;

#[test]
fn an_annotated_model_gains_a_ledger_state_and_a_residual_before_its_annotation() {
    let text = expand(DAMPED);
    let ledger = text.find("Real energy_ledger").expect("ledger declared");
    let annotation = text.find("annotation(experiment").expect("annotation kept");
    assert!(
        ledger < annotation,
        "generated elements precede the annotation:\n{text}"
    );
    for line in [
        "public\n",
        "initial equation\n  energy_ledger = (0.5 * (x ^ 2 + v ^ 2));",
        "der(energy_ledger) = (0) - (b * v ^ 2);",
        "energy_residual = (0.5 * (x ^ 2 + v ^ 2)) - energy_ledger;",
    ] {
        assert!(text.contains(line), "missing `{line}` in:\n{text}");
    }
}

#[test]
fn the_expansion_is_itself_a_modelica_program_that_expands_to_itself() {
    let once = expand(DAMPED);
    rumoca_phase_parse::parse_to_ast(&once, "Expanded.mo").expect("expansion parses");
    // The ledger is ordinary Modelica now; only the annotation would expand
    // again, so a second pass is refused as a name collision, never a silent
    // second ledger.
    assert_eq!(refuse(&once).rule, Rule::EnergyNameCollision);
}

#[test]
fn nested_classes_expand_and_a_source_without_the_annotation_is_untouched() {
    let package = format!("package P\n{DAMPED}\nend P;\n");
    assert!(expand(&package).contains("energy_residual"));
    let plain =
        "model Plain\n  Real x(start = 1, fixed = true);\nequation\n  der(x) = -x;\nend Plain;\n";
    assert!(!may_expand(plain));
    assert_eq!(expand(plain), plain);
}

#[test]
fn energy_r1_requires_stored_and_named_known_arguments() {
    for annotation in [
        "__rumoca(Energy(supply = 0))",
        "__rumoca(Energy(stored = x, loss = 0))",
        "__rumoca(Energy(stored = x, stored = x))",
    ] {
        let source = format!(
            "model M\n  Real x(start = 1, fixed = true);\nequation\n  der(x) = -x;\n  annotation({annotation});\nend M;\n"
        );
        let refusal = refuse(&source);
        assert_eq!(refusal.rule, Rule::EnergyForm, "{annotation}: {refusal}");
        assert!(
            refusal.to_string().starts_with("energy refusal [EN-R1]"),
            "{refusal}"
        );
    }
}

#[test]
fn energy_r2_refuses_a_class_that_is_not_a_model_or_block() {
    let source = "record R\n  Real x;\n  annotation(__rumoca(Energy(stored = x)));\nend R;\n";
    assert_eq!(refuse(source).rule, Rule::EnergyClass);
}

#[test]
fn energy_r3_refuses_a_repeated_energy_annotation() {
    let source = "model M\n  Real x(start = 1, fixed = true);\nequation\n  der(x) = -x;\n  \
                  annotation(__rumoca(Energy(stored = x), Energy(stored = x)));\nend M;\n";
    assert_eq!(refuse(source).rule, Rule::EnergyRepeated);
}

#[test]
fn energy_r4_refuses_a_declared_generated_name() {
    let source = "model M\n  Real energy_residual = 0;\n  Real x(start = 1, fixed = true);\nequation\n  \
                  der(x) = -x;\n  annotation(__rumoca(Energy(stored = x)));\nend M;\n";
    assert_eq!(refuse(source).rule, Rule::EnergyNameCollision);
}
