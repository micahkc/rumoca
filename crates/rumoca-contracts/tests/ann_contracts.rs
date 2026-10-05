//! ANN (Annotation) contract tests - MLS §18

use rumoca_contracts::test_support::{
    expect_parse_err_with_code, expect_resolve_failure_with_code, expect_success,
};

// =============================================================================
// ANN-001: Forbidden constructs
// "final, each, element-redeclaration, element-replaceable shall not be used in annotations"
// =============================================================================

#[test]
fn ann_001_component_annotation_each_rejected() {
    expect_parse_err_with_code(
        r#"
        model Test
            Real x annotation(each Evaluate = true);
        end Test;
    "#,
        "EP001",
    );
}

#[test]
fn ann_001_class_annotation_redeclare_rejected() {
    expect_parse_err_with_code(
        r#"
        model Base
        end Base;

        model Test
            annotation(redeclare model Variant = Base);
        end Test;
    "#,
        "EP001",
    );
}

#[test]
fn ann_001_extends_annotation_replaceable_rejected() {
    expect_parse_err_with_code(
        r#"
        model Base
        end Base;

        model Test
            extends Base annotation(replaceable model Variant = Base);
        end Test;
    "#,
        "EP001",
    );
}

// =============================================================================
// ANN-008: Evaluate scope
// "Annotation Evaluate is only allowed for parameters and constants"
// =============================================================================

#[test]
fn ann_008_parameter_evaluate_ok() {
    expect_success(
        r#"
        model Test
            parameter Real p = 2 annotation(Evaluate = true);
            Real x;
        equation
            x = p;
        end Test;
    "#,
        "Test",
    );
}

#[test]
fn ann_008_variable_evaluate_rejected() {
    expect_resolve_failure_with_code(
        r#"
        model Test
            Real p annotation(Evaluate = true);
        equation
            p = 1;
        end Test;
    "#,
        "Test",
        "ER070",
    );
}

#[test]
fn ann_008_function_local_evaluate_ignored() {
    expect_success(
        r#"
        function ToVector
            input Real x[:];
            output Real y[size(x, 1)];
        protected
            Integer n = size(x, 1) annotation(Evaluate = true);
        algorithm
            for i in 1:n loop
                y[i] := x[i];
            end for;
        end ToVector;

        model Test
            Real x[2] = ToVector({1.0, 2.0});
        end Test;
    "#,
        "Test",
    );
}

#[test]
fn ann_008_class_annotation_evaluate_rejected() {
    expect_resolve_failure_with_code(
        r#"
        model Test
            annotation(Evaluate = true);
        end Test;
    "#,
        "Test",
        "ER070",
    );
}

#[test]
fn ann_008_extends_annotation_evaluate_rejected() {
    expect_resolve_failure_with_code(
        r#"
        model Base
        end Base;

        model Test
            extends Base annotation(Evaluate = true);
        end Test;
    "#,
        "Test",
        "ER070",
    );
}

// =============================================================================
// ANN-003: Non-empty unit shall match unit-expression in chapter 19
// =============================================================================

#[test]
fn ann_003_invalid_unit_expression_rejected() {
    rumoca_contracts::test_support::expect_failure_in_phase_with_code(
        r#"
        model M
            Real x(unit = "m/s/s") = 1;
        end M;
    "#,
        "M",
        rumoca_compile::compile::FailedPhase::Typecheck,
        "ET010",
    );
}

// =============================================================================
// ANN-010: If StopTime is set in non-partial model, it is required to be a
// simulation model
// =============================================================================

#[test]
fn ann_010_experiment_stop_time_carried_to_simulation_model() {
    let result = rumoca_contracts::test_support::expect_success(
        r#"
        model M
            Real x(start = 0, fixed = true);
        equation
            der(x) = 1;
            annotation(experiment(StopTime = 2.0));
        end M;
    "#,
        "M",
    );
    assert_eq!(
        result.experiment_stop_time,
        Some(2.0),
        "experiment StopTime must reach the simulation model metadata"
    );
}

// =============================================================================
// ANN-013: Standard annotations shall only be used where their semantics is
// defined
// =============================================================================

#[test]
fn ann_013_experiment_on_function_warns() {
    rumoca_contracts::test_support::expect_compile_warning(
        r#"
        model M
            function F
                input Real u;
                output Real y;
            algorithm
                y := u;
                annotation(experiment(StopTime = 1.0));
            end F;
            Real z = F(1.0);
        end M;
    "#,
        "M",
        "WR003",
    );
}

// =============================================================================
// ANN-014: Class with TestCase annotation shall not be used in other models
// unless those also have TestCase
// =============================================================================

#[test]
fn ann_014_testcase_class_reuse_warns() {
    rumoca_contracts::test_support::expect_compile_warning(
        r#"
        model M
            model Tc
                Real x = 1;
                annotation(TestCase(shouldPass = true));
            end Tc;
            Tc t;
        end M;
    "#,
        "M",
        "WR004",
    );
}

// =============================================================================
// ANN-009: For non-evaluable parameter, Evaluate has no impact; issue warning
// =============================================================================

#[test]
fn ann_009_evaluate_on_unbound_parameter_warns() {
    rumoca_contracts::test_support::expect_compile_warning(
        r#"
        model M
            parameter Real p = 1 annotation(Evaluate = true);
            parameter Real q(start = 1) annotation(Evaluate = true);
            Real x = p + q;
        end M;
    "#,
        "M",
        "WR005",
    );
}

// =============================================================================
// ANN-017: Evaluate = true on an evaluable parameter proposes using its value
// during symbolic processing, after which the value cannot change
// =============================================================================

const ANN_017_MODEL: &str = r#"
    model M
        parameter Real k = 2 annotation(Evaluate = true);
        final parameter Real c = 2 * k;
        parameter Real t = 1;
        final parameter Real ct = 2 * t;
        Real x(start = 1, fixed = true);
    equation
        der(x) = -c * t * x / ct;
    end M;
"#;

#[test]
fn ann_017_evaluate_and_final_parameters_are_marked_evaluable() {
    let result = expect_success(ANN_017_MODEL, "M");
    let marked = result.dae.inspect(|view| {
        view.variables()
            .filter(|(_, variable)| variable.is_evaluable())
            .map(|(_, variable)| variable.name().to_string())
            .collect::<Vec<_>>()
    });
    assert_eq!(
        marked,
        ["k", "c"],
        "a final parameter over an ordinary parameter stays unevaluated"
    );
}

#[test]
fn ann_017_folded_parameters_keep_their_values_in_simulation() {
    let trace = rumoca_contracts::test_support::simulate_model(ANN_017_MODEL, "M", 1.0);
    let expected = (-2.0_f64).exp();
    let actual = trace.final_value("x");
    assert!(
        (actual - expected).abs() < 1e-4,
        "x(1) = {actual}, expected {expected}"
    );
}

// =============================================================================
// ANN-018: vendor annotations `__NameOfVendor(...)` carry tool data without
// language semantics; Rumoca preserves them as plain data on the DAE
// =============================================================================

#[test]
fn ann_018_vendor_annotations_reach_the_dae() {
    use rumoca_core::VendorAnnotationValue as V;
    let result = expect_success(
        r#"
        model Base
            Real b annotation(__V(inherited = true));
        end Base;
        model M
            extends Base;
            parameter Real k = 1 annotation(Evaluate = true, __V(n = -2, r = 0.25));
            Real x(start = 1, fixed = true)
                annotation(__V(flag, s = "txt", l = {1, 2.5}, ref = a.b, o(e = -1.5)), Dialog(group = "g"));
        equation
            der(x) = -k * x;
            b = x;
            annotation(__Tool(method = "lti"), experiment(StopTime = 1));
        end M;
    "#,
        "M",
    );
    let model = result.dae.model_annotations();
    assert_eq!(model.len(), 1, "only `__` entries are kept: {model:?}");
    let V::Object(tool) = model.get("__Tool").expect("model vendor annotation") else {
        panic!("class modification becomes an object");
    };
    assert_eq!(tool.get("method"), Some(&V::String("lti".into())));
    let annotations = result.dae.inspect(|view| {
        view.variables()
            .map(|(_, variable)| {
                (
                    variable.name().to_string(),
                    variable.vendor_annotations().clone(),
                )
            })
            .collect::<std::collections::BTreeMap<_, _>>()
    });
    let entry = |name: &str| match annotations[name].get("__V") {
        Some(V::Object(entries)) => entries.clone(),
        other => panic!("{name}: expected an object, got {other:?}"),
    };
    let x = entry("x");
    assert_eq!(x.get("flag"), Some(&V::Boolean(true)));
    assert_eq!(x.get("s"), Some(&V::String("txt".into())));
    assert_eq!(
        x.get("l"),
        Some(&V::List(vec![V::Integer(1), V::Real(2.5)]))
    );
    assert_eq!(x.get("ref"), Some(&V::String("a.b".into())));
    let V::Object(o) = x.get("o").expect("nested modification") else {
        panic!("nested class modification becomes an object");
    };
    assert_eq!(o.get("e"), Some(&V::Real(-1.5)));
    assert_eq!(entry("k").get("n"), Some(&V::Integer(-2)));
    assert_eq!(entry("b").get("inherited"), Some(&V::Boolean(true)));
}
