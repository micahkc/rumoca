//! MLS §7.3 redeclarations nested in modifiers, and MLS §7.3.2
//! constraining-clause modifiers.
//!
//! Expected values were cross-checked against OpenModelica's
//! `instantiateModel` for the same sources.

use super::*;

const SOURCE: &str = r#"
partial model C input Real x; output Real u; end C;
model C1 extends C; equation u = -x; end C1;
model C2 extends C; equation u = -2*x; end C2;
model C3 extends C; parameter Real k = 1; equation u = -k*x; end C3;
model Loop
  replaceable C1 ctrl constrainedby C;
  Real x(start = 1, fixed = true);
equation
  ctrl.x = x; der(x) = ctrl.u;
end Loop;
model LoopM
  replaceable model M = C1 constrainedby C;
  M ctrl;
  Real x(start = 1, fixed = true);
equation
  ctrl.x = x; der(x) = ctrl.u;
end LoopM;
model Loop2 extends Loop; end Loop2;
model Outer Loop cl; end Outer;
model Outer2 Outer o; end Outer2;
model OuterM LoopM cl; end OuterM;
model WrapL replaceable model L = Loop; L w; end WrapL;

model ShortNested = Outer(cl(redeclare C2 ctrl));
model ExtendsNested extends Outer(cl(redeclare C2 ctrl)); end ExtendsNested;
model DeclNested Outer o(cl(redeclare C2 ctrl)); end DeclNested;
model DeepNested = Outer2(o(cl(redeclare C3 ctrl(k = 3))));
model DeepDecl Outer2 a(o(cl(redeclare C3 ctrl(k = 4)))); end DeepDecl;
model DottedNested Outer2 a(o.cl(redeclare C3 ctrl(k = 9))); end DottedNested;
model DottedExtends = Outer2(o.cl(redeclare C2 ctrl));
model InheritedTarget = Loop2(redeclare C2 ctrl);
model ClassNestedArgs OuterM w(cl(redeclare model M = C3(k = 5))); end ClassNestedArgs;
model ClassExtendsArgs = LoopM(redeclare model M = C3(k = 6));
model ClassWithNested = WrapL(redeclare model L = Loop(redeclare C3 ctrl(k = 8)));
model DottedValue Outer2 a(o.cl(x(start = 4))); end DottedValue;
model DottedExtendsValue = Outer2(o.cl(x(start = 3)));
model BadNestedTarget = Outer(cl(redeclare C2 nosuch));
model BadEnclosing = Outer2(nosuch(redeclare C2 ctrl));
model BadDirectTarget = Loop(redeclare C2 nosuch);

model Plant
  parameter Real x0 = 0;
  parameter Real y0 = 0;
  Real x(start = x0, fixed = true);
equation
  der(x) = -x;
end Plant;
model Plant2 extends Plant; end Plant2;
model CbTop replaceable Plant p constrainedby Plant(x0 = 5); end CbTop;
model CbTopRedeclared = CbTop(redeclare Plant2 p);
model CbDecl replaceable Plant p(x0 = 3, y0 = 4) constrainedby Plant(x0 = 5); end CbDecl;
model CbDeclRedeclared = CbDecl(redeclare Plant2 p);
model CbDeclRedeclaredInDecl CbDecl t(redeclare Plant2 p); end CbDeclRedeclaredInDecl;
model CbDeclRedeclaredArgs = CbDecl(redeclare Plant2 p(x0 = 8));
model CbExtends extends CbDecl(p(y0 = 7)); end CbExtends;
model CbInComponent CbTop t; end CbInComponent;
model CbClass replaceable model M = Plant constrainedby Plant(x0 = 5); M p; end CbClass;
model CbClassRedeclared = CbClass(redeclare model M = Plant2);
model CbClassOwnArgs
  replaceable model M = Plant(x0 = 3) constrainedby Plant(x0 = 5);
  M p;
end CbClassOwnArgs;
model CbClassRedeclaredArgs = CbClass(redeclare model M = Plant2(x0 = 9));
model CbClassInComponent CbClass w(redeclare model M = Plant2); end CbClassInComponent;
"#;

fn instantiate(model: &str) -> InstantiationOutcome {
    let parsed = rumoca_phase_parse::parse_to_ast(SOURCE, "NestedRedeclare.mo").unwrap();
    let mut tree = ast::ClassTree::from_parsed(parsed);
    tree.source_map.add("NestedRedeclare.mo", SOURCE);
    let resolved = rumoca_phase_resolve::resolve(ast::ParsedTree::new(tree)).unwrap();
    let tree = resolved.into_inner();
    instantiate_model_with_outcome(&tree, model)
}

fn overlay(model: &str) -> ast::InstanceOverlay {
    match instantiate(model) {
        InstantiationOutcome::Success(overlay) => overlay,
        InstantiationOutcome::Error(error) => panic!("{model} must instantiate: {error}"),
        InstantiationOutcome::NeedsInner { .. } => panic!("{model} needs no inner"),
    }
}

fn component<'a>(overlay: &'a ast::InstanceOverlay, name: &str) -> &'a ast::InstanceData {
    overlay
        .components
        .values()
        .find(|component| component.qualified_name.to_flat_string() == name)
        .unwrap_or_else(|| panic!("missing {name}"))
}

/// The selected classes are top-level, so their names are unqualified.
fn type_name<'a>(overlay: &'a ast::InstanceOverlay, name: &str) -> &'a str {
    &component(overlay, name).type_name
}

fn binding(overlay: &ast::InstanceOverlay, name: &str) -> String {
    component(overlay, name)
        .binding
        .as_ref()
        .unwrap_or_else(|| panic!("{name} has no binding"))
        .to_string()
}

fn start(overlay: &ast::InstanceOverlay, name: &str) -> String {
    component(overlay, name)
        .start
        .as_ref()
        .unwrap_or_else(|| panic!("{name} has no start"))
        .to_string()
}

fn assert_redeclare_error(model: &str) {
    match instantiate(model) {
        InstantiationOutcome::Error(error) => assert!(
            matches!(*error, InstantiateError::RedeclareError { .. }),
            "{model}: unexpected error {error}"
        ),
        _ => panic!("{model}: a redeclaration that targets nothing must not be dropped"),
    }
}

#[test]
fn nested_component_redeclare_reaches_the_inner_component() {
    for (model, path) in [
        ("ShortNested", "cl.ctrl"),
        ("ExtendsNested", "cl.ctrl"),
        ("DeclNested", "o.cl.ctrl"),
        ("DottedExtends", "o.cl.ctrl"),
        ("InheritedTarget", "ctrl"),
    ] {
        let instance = overlay(model);
        assert_eq!(type_name(&instance, path), "C2", "{model}");
    }
}

#[test]
fn deep_nested_redeclare_keeps_its_own_modifiers() {
    for (model, path, k) in [
        ("DeepNested", "o.cl.ctrl", "3"),
        ("DeepDecl", "a.o.cl.ctrl", "4"),
        ("DottedNested", "a.o.cl.ctrl", "9"),
    ] {
        let instance = overlay(model);
        assert_eq!(type_name(&instance, path), "C3", "{model}");
        assert_eq!(binding(&instance, &format!("{path}.k")), k, "{model}");
    }
}

#[test]
fn nested_class_redeclare_selects_the_class_with_its_modifiers() {
    for (model, path, k) in [
        ("ClassNestedArgs", "w.cl.ctrl.k", "5"),
        ("ClassExtendsArgs", "ctrl.k", "6"),
        ("ClassWithNested", "w.ctrl.k", "8"),
    ] {
        assert_eq!(binding(&overlay(model), path), k, "{model}");
    }
}

#[test]
fn dotted_modifier_paths_reach_the_named_element() {
    assert_eq!(start(&overlay("DottedValue"), "a.o.cl.x"), "4");
    assert_eq!(start(&overlay("DottedExtendsValue"), "o.cl.x"), "3");
}

#[test]
fn redeclare_without_a_target_is_an_error() {
    assert_redeclare_error("BadNestedTarget");
    assert_redeclare_error("BadEnclosing");
    assert_redeclare_error("BadDirectTarget");
}

#[test]
fn constrainedby_modifiers_apply_without_redeclaration() {
    assert_eq!(binding(&overlay("CbTop"), "p.x0"), "5");
    assert_eq!(binding(&overlay("CbInComponent"), "t.p.x0"), "5");
    assert_eq!(binding(&overlay("CbClass"), "p.x0"), "5");
}

#[test]
fn declaration_modifiers_override_constrainedby_modifiers() {
    let declared = overlay("CbDecl");
    assert_eq!(binding(&declared, "p.x0"), "3");
    assert_eq!(binding(&declared, "p.y0"), "4");
    let extended = overlay("CbExtends");
    assert_eq!(binding(&extended, "p.x0"), "3");
    assert_eq!(binding(&extended, "p.y0"), "7");
    assert_eq!(binding(&overlay("CbClassOwnArgs"), "p.x0"), "3");
}

#[test]
fn redeclaration_keeps_only_constrainedby_and_its_own_modifiers() {
    assert_eq!(binding(&overlay("CbTopRedeclared"), "p.x0"), "5");
    for (model, prefix) in [("CbDeclRedeclared", "p"), ("CbDeclRedeclaredInDecl", "t.p")] {
        let redeclared = overlay(model);
        assert_eq!(
            binding(&redeclared, &format!("{prefix}.x0")),
            "5",
            "{model}"
        );
        assert_eq!(
            binding(&redeclared, &format!("{prefix}.y0")),
            "0",
            "{model}"
        );
    }
    assert_eq!(binding(&overlay("CbDeclRedeclaredArgs"), "p.x0"), "8");
    assert_eq!(binding(&overlay("CbClassRedeclared"), "p.x0"), "5");
    assert_eq!(binding(&overlay("CbClassRedeclaredArgs"), "p.x0"), "9");
    assert_eq!(binding(&overlay("CbClassInComponent"), "w.p.x0"), "5");
}
