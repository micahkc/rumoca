//! Extraction of vendor annotations (`__Name(...)`, MLS §18.1) from an
//! annotation clause into plain data (SPEC_0022 ANN-018).

use std::sync::Arc;

use rumoca_core::{
    ArrayConstructor, OpUnary, VendorAnnotationValue, VendorAnnotations, is_vendor_annotation_name,
};

use crate::{ComponentReference, Expression, TerminalType};

/// The vendor entries of one annotation clause, keyed by entry name.
///
/// Only top-level entries whose name starts with `__` are kept; every other
/// annotation is ignored here and keeps its own semantics.
pub fn vendor_annotations(annotation: &[Expression]) -> VendorAnnotations {
    let mut entries = VendorAnnotations::new();
    for expression in annotation {
        if let Some((name, value)) = entry(expression)
            && is_vendor_annotation_name(&name)
        {
            entries.insert(name, value);
        }
    }
    entries
}

/// One `name = value`, `name(...)`, or bare `name` modification entry.
fn entry(expression: &Expression) -> Option<(String, VendorAnnotationValue)> {
    match expression {
        Expression::ClassModification {
            target,
            modifications,
            ..
        } => Some((dotted(target), modification_object(modifications))),
        Expression::Modification { target, value, .. } => Some((dotted(target), value_of(value))),
        Expression::NamedArgument { name, value, .. } => {
            Some((name.text.to_string(), value_of(value)))
        }
        // `name(mods) = value`: the modification tree carries the structure.
        Expression::Binary {
            op: rumoca_core::OpBinary::Assign,
            lhs,
            ..
        } => entry(lhs),
        Expression::FunctionCall { comp, args, .. } => {
            Some((dotted(comp), modification_object(args)))
        }
        Expression::ComponentReference(target) => {
            Some((dotted(target), VendorAnnotationValue::Boolean(true)))
        }
        _ => None,
    }
}

/// A class modification: an object of its entries, or `true` when it has none
/// (a bare element name is recorded by the parser as an empty modification).
fn modification_object(modifications: &[Expression]) -> VendorAnnotationValue {
    let mut object = VendorAnnotations::new();
    for modification in modifications {
        if let Some((name, value)) = entry(modification) {
            object.insert(name, value);
        }
    }
    if object.is_empty() {
        VendorAnnotationValue::Boolean(true)
    } else {
        VendorAnnotationValue::Object(object)
    }
}

fn value_of(expression: &Expression) -> VendorAnnotationValue {
    match expression {
        Expression::Terminal {
            terminal_type,
            token,
            ..
        } => terminal(terminal_type, &token.text).unwrap_or_else(|| source_text(expression)),
        Expression::Unary {
            op: OpUnary::Minus | OpUnary::DotMinus,
            rhs,
            ..
        } => negated(rhs).unwrap_or_else(|| source_text(expression)),
        Expression::Unary {
            op: OpUnary::Plus | OpUnary::DotPlus,
            rhs,
            ..
        } => numeric(rhs).unwrap_or_else(|| source_text(expression)),
        Expression::Parenthesized { inner, .. } => value_of(inner),
        Expression::ComponentReference(reference) => {
            VendorAnnotationValue::String(reference.to_string())
        }
        Expression::Array {
            elements,
            kind: ArrayConstructor::Array,
            ..
        } => VendorAnnotationValue::List(elements.iter().map(value_of).collect()),
        Expression::ClassModification { modifications, .. } => modification_object(modifications),
        _ => source_text(expression),
    }
}

fn terminal(terminal_type: &TerminalType, text: &Arc<str>) -> Option<VendorAnnotationValue> {
    match terminal_type {
        TerminalType::UnsignedInteger => Some(
            text.parse::<i64>()
                .map(VendorAnnotationValue::Integer)
                .or_else(|_| text.parse::<f64>().map(VendorAnnotationValue::Real))
                .ok()?,
        ),
        TerminalType::UnsignedReal => text.parse::<f64>().ok().map(VendorAnnotationValue::Real),
        TerminalType::String => Some(VendorAnnotationValue::String(text.to_string())),
        TerminalType::Bool => match text.as_ref() {
            "true" => Some(VendorAnnotationValue::Boolean(true)),
            "false" => Some(VendorAnnotationValue::Boolean(false)),
            _ => None,
        },
        TerminalType::Empty | TerminalType::End => None,
    }
}

fn numeric(expression: &Expression) -> Option<VendorAnnotationValue> {
    match value_of(expression) {
        value @ (VendorAnnotationValue::Integer(_) | VendorAnnotationValue::Real(_)) => Some(value),
        _ => None,
    }
}

fn negated(expression: &Expression) -> Option<VendorAnnotationValue> {
    match numeric(expression)? {
        VendorAnnotationValue::Integer(value) => {
            Some(VendorAnnotationValue::Integer(value.checked_neg()?))
        }
        VendorAnnotationValue::Real(value) => Some(VendorAnnotationValue::Real(-value)),
        _ => None,
    }
}

fn source_text(expression: &Expression) -> VendorAnnotationValue {
    VendorAnnotationValue::String(expression.to_string())
}

fn dotted(reference: &ComponentReference) -> String {
    reference.to_string()
}
