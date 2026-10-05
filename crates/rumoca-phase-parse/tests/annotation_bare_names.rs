//! SPEC_0022 ANN-018: inside an annotation clause a bare element name is
//! kept (as an empty class modification) so vendor annotations retain it;
//! outside annotations it is still dropped (ANN-002).

use rumoca_core::VendorAnnotationValue as V;
use rumoca_ir_ast::{Expression, vendor_annotations};
use rumoca_phase_parse::parse_to_ast;

const SOURCE: &str = r#"
model M
  record R
    Real a = 1;
  end R;
  R r(a);
  Real x annotation(__V(flag, b(deep), c = 1), Dialog(enable));
equation
  x = 1;
  annotation(__W(top), __Bare);
end M;
"#;

#[test]
fn annotation_bare_names_are_kept_and_modification_bare_names_dropped() {
    let ast = parse_to_ast(SOURCE, "M.mo").expect("parse");
    let model = &ast.classes["M"];

    let x = vendor_annotations(&model.components["x"].annotation);
    let Some(V::Object(entries)) = x.get("__V") else {
        panic!("vendor annotation object expected, got {x:?}");
    };
    assert_eq!(entries.get("flag"), Some(&V::Boolean(true)));
    let Some(V::Object(nested)) = entries.get("b") else {
        panic!("nested modification expected");
    };
    assert_eq!(nested.get("deep"), Some(&V::Boolean(true)));
    assert_eq!(entries.get("c"), Some(&V::Integer(1)));
    assert!(x.get("Dialog").is_none(), "non-vendor entries are ignored");

    let class = vendor_annotations(&model.annotation);
    let Some(V::Object(top)) = class.get("__W") else {
        panic!("class vendor annotation expected, got {class:?}");
    };
    assert_eq!(top.get("top"), Some(&V::Boolean(true)));
    assert_eq!(class.get("__Bare"), Some(&V::Boolean(true)));

    // The component modification `r(a)` keeps its historical empty entry.
    let modifications = &model.components["r"].modifications;
    assert!(
        modifications
            .values()
            .all(|value| !matches!(value, Expression::ClassModification { .. })),
        "bare names outside annotations stay dropped: {modifications:?}"
    );
}
