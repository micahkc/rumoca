//! Class provenance of component instances (`flat::Model::component_provenance`).
//!
//! For every class-typed component instance this records which class was
//! instantiated (after redeclarations), the class named by the declaration,
//! the file the class came from, the classes it extends, whether a
//! redeclaration changed it, the modifiers written on the declaration, and the
//! instance's effective parameters with their values evaluated exactly.
//!
//! Descriptive metadata only: no phase reads it. A consumer that accepts a
//! component by its class (DynaCert accepts exactly the library classes
//! `DynaCert.Assume.*` / `DynaCert.Guarantee.*`, modified by parameters only)
//! reads `class_name`, `modified_class` and `parameters`.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use rumoca_core::{DefId, Expression, Literal, OpBinary, OpUnary, Subscript, Variability};
use rumoca_ir_ast as ast;
use rumoca_ir_flat as flat;

/// Depth limit for following parameter bindings (guards against cycles).
const MAX_DEPTH: usize = 64;

pub(crate) fn collect(
    tree: &ast::ClassTree,
    overlay: &ast::InstanceOverlay,
    flat: &flat::Model,
) -> Vec<flat::ComponentProvenance> {
    let mut out = Vec::new();
    for component in overlay.components.values() {
        if component.is_primitive
            || crate::is_in_disabled_component(
                &component.qualified_name,
                &overlay.disabled_components,
            )
        {
            continue;
        }
        out.push(component_provenance(tree, overlay, flat, component));
    }
    out
}

fn component_provenance(
    tree: &ast::ClassTree,
    overlay: &ast::InstanceOverlay,
    flat: &flat::Model,
    component: &ast::InstanceData,
) -> flat::ComponentProvenance {
    let path = component.qualified_name.to_flat_string();
    let instantiated = overlay
        .classes
        .values()
        .find(|class| class.owner_component_id == Some(component.instance_id));
    let class_def_id = instantiated
        .and_then(|class| class.class_def_id)
        .or(component.type_def_id);
    let declaration = component
        .component_ref
        .as_ref()
        .and_then(|reference| declaring_component(tree, reference.target_def_id()));
    let declared_def_id = declaration.and_then(|decl| decl.type_def_id);
    let class_name = class_def_id.and_then(|id| tree.def_map.get(&id).cloned());
    let declared_class = declared_def_id
        .and_then(|id| tree.def_map.get(&id).cloned())
        .or_else(|| declaration.map(|decl| decl.type_name.to_string()));
    let class_def = class_def_id.and_then(|id| tree.get_class_by_def_id(id));
    let class_file = class_def
        .and_then(|class| tree.source_map.name(class.location.source))
        .map(str::to_string);
    let top_package = class_name
        .as_deref()
        .map(|name| name.split('.').next().unwrap_or(name).to_string());
    let mut extends = Vec::new();
    if let Some(class) = class_def {
        collect_extends(tree, class, &mut extends, 0);
    }
    let modifiers = declaration
        .map(|decl| modifiers_of(tree, decl))
        .unwrap_or_default();
    let redeclare_modifiers = modifiers.iter().any(|m| m.redeclare);
    let redeclared = match (class_def_id, declared_def_id) {
        (Some(a), Some(b)) => a != b,
        _ => false,
    };
    let class_overrides = !component.class_overrides.is_empty()
        || instantiated.is_some_and(|class| !class.class_overrides.is_empty())
        || component.has_forwarding_class_redeclare;
    let modified_class =
        redeclared || redeclare_modifiers || class_overrides || !extends.is_empty();
    flat::ComponentProvenance {
        parameters: parameters_of(tree, flat, &path),
        path,
        class_name,
        declared_class,
        class_file,
        top_package,
        extends,
        redeclared,
        redeclare_modifiers,
        class_overrides,
        modified_class,
        modifiers,
    }
}

/// The component declaration a component reference's target `DefId` names.
fn declaring_component(tree: &ast::ClassTree, def_id: DefId) -> Option<&ast::Component> {
    let qualified = tree.def_map.get(&def_id)?;
    let (class, name) = qualified.rsplit_once('.')?;
    tree.get_class_by_qualified_name(class)?
        .components
        .get(name)
}

fn collect_extends(
    tree: &ast::ClassTree,
    class: &ast::ClassDef,
    out: &mut Vec<String>,
    depth: usize,
) {
    if depth > MAX_DEPTH {
        return;
    }
    for ext in &class.extends {
        let Some(base_id) = ext.base_def_id else {
            out.push(ext.base_name.to_string());
            continue;
        };
        let name = tree
            .def_map
            .get(&base_id)
            .cloned()
            .unwrap_or_else(|| ext.base_name.to_string());
        if out.contains(&name) {
            continue;
        }
        out.push(name);
        if let Some(base) = tree.get_class_by_def_id(base_id) {
            collect_extends(tree, base, out, depth + 1);
        }
    }
}

/// Source text of an expression span, widened to balanced brackets: some
/// expression spans stop at the last element of `{a, b}` or start inside a
/// leading `(`, and an `if`-expression span starts at its first condition.
fn span_text(tree: &ast::ClassTree, span: rumoca_core::Span) -> Option<String> {
    let (_, content) = tree.source_map.get_source(span.source)?;
    let bytes = content.as_bytes();
    let (mut start, mut end) = (span.start.0, span.end.0);
    content.get(start..end)?;
    let depth = |a: usize, b: usize| {
        content[a..b].bytes().fold(0i64, |d, c| match c {
            b'(' | b'{' | b'[' => d + 1,
            b')' | b'}' | b']' => d - 1,
            _ => d,
        })
    };
    let mut open = depth(start, end);
    while open > 0 && end < bytes.len() {
        match bytes[end] {
            b')' | b'}' | b']' => open -= 1,
            b'(' | b'{' | b'[' => open += 1,
            _ => {}
        }
        end += 1;
    }
    while open < 0 && start > 0 {
        start -= 1;
        match bytes[start] {
            b'(' | b'{' | b'[' => open += 1,
            b')' | b'}' | b']' => open -= 1,
            _ => {}
        }
    }
    Some(content[start..end].to_string())
}

/// `span_text` of a flat binding, with the `if` an `if`-expression span omits.
fn binding_text(tree: &ast::ClassTree, binding: &Expression) -> Option<String> {
    let span = binding.span()?;
    let text = span_text(tree, span)?;
    if !matches!(binding, Expression::If { .. }) || text.starts_with("if") {
        return Some(text);
    }
    let (_, content) = tree.source_map.get_source(span.source)?;
    let before = content.get(..span.start.0)?.trim_end();
    before
        .strip_suffix("if")
        .map(|_| format!("if {text}"))
        .or(Some(text))
}

fn modifiers_of(tree: &ast::ClassTree, decl: &ast::Component) -> Vec<flat::ModifierProvenance> {
    decl.source_modifications
        .iter()
        .enumerate()
        .map(|(index, expr)| {
            let name = match expr {
                ast::Expression::Modification { target, .. }
                | ast::Expression::ClassModification { target, .. } => target.to_string(),
                ast::Expression::NamedArgument { name, .. } => name.text.to_string(),
                ast::Expression::ComponentReference(target) => target.to_string(),
                _ => String::new(),
            };
            let flag = |flags: &[bool]| flags.get(index).copied().unwrap_or(false);
            flat::ModifierProvenance {
                name,
                text: span_text(tree, expr.span()),
                each: flag(&decl.source_modification_each_flags),
                is_final: flag(&decl.source_modification_final_flags),
                redeclare: flag(&decl.source_modification_redeclare_flags),
            }
        })
        .collect()
}

fn parameters_of(
    tree: &ast::ClassTree,
    flat: &flat::Model,
    path: &str,
) -> Vec<flat::ParameterProvenance> {
    let prefix = format!("{path}.");
    flat.variables
        .iter()
        .filter(|(_, var)| {
            matches!(
                var.variability,
                Variability::Parameter(_) | Variability::Constant(_)
            )
        })
        .filter_map(|(name, var)| {
            let member = name.as_str().strip_prefix(&prefix)?;
            if member.contains('.') {
                return None;
            }
            Some(flat::ParameterProvenance {
                name: member.to_string(),
                flat_name: name.as_str().to_string(),
                binding_text: var.binding.as_ref().and_then(|b| binding_text(tree, b)),
                value: var
                    .binding
                    .as_ref()
                    .and_then(|binding| Evaluator { flat }.eval(binding, 0))
                    .map(|value| {
                        if var.is_discrete_type {
                            value
                        } else {
                            value.as_real()
                        }
                    })
                    .map(Value::into_provenance),
            })
        })
        .collect()
}

/// An exactly evaluated value.
#[derive(Debug, Clone, PartialEq)]
enum Value {
    Rational(BigRational),
    /// An Integer (kept apart from Real so the provenance says which it was).
    Integer(i64),
    Boolean(bool),
    String(String),
    Enumeration(String, i64),
    Array(Vec<Value>),
}

impl Value {
    fn into_provenance(self) -> flat::ProvenanceValue {
        match self {
            Value::Rational(q) => flat::ProvenanceValue::Rational {
                value: rational_text(&q),
            },
            Value::Integer(value) => flat::ProvenanceValue::Integer { value },
            Value::Boolean(value) => flat::ProvenanceValue::Boolean { value },
            Value::String(value) => flat::ProvenanceValue::String { value },
            Value::Enumeration(value, ordinal) => {
                flat::ProvenanceValue::Enumeration { value, ordinal }
            }
            Value::Array(elements) => flat::ProvenanceValue::Array {
                elements: elements.into_iter().map(Value::into_provenance).collect(),
            },
        }
    }

    /// The value of a Real-typed parameter: Integer literals read as rationals.
    fn as_real(self) -> Value {
        match self {
            Value::Integer(i) => Value::Rational(BigRational::from_integer(BigInt::from(i))),
            Value::Array(xs) => Value::Array(xs.into_iter().map(Value::as_real).collect()),
            other => other,
        }
    }

    fn number(&self) -> Option<BigRational> {
        match self {
            Value::Rational(q) => Some(q.clone()),
            Value::Integer(i) => Some(BigRational::from_integer(BigInt::from(*i))),
            _ => None,
        }
    }

    /// Integer-like value for comparisons and enumeration equality.
    fn ordinal(&self) -> Option<BigRational> {
        match self {
            Value::Enumeration(_, k) => Some(BigRational::from_integer(BigInt::from(*k))),
            other => other.number(),
        }
    }
}

fn rational_text(q: &BigRational) -> String {
    if q.denom().is_one() {
        q.numer().to_string()
    } else {
        format!("{}/{}", q.numer(), q.denom())
    }
}

/// The exact rational a finite `f64` literal denotes, read from its shortest
/// round-trip decimal text (the text a Modelica literal of up to 17 significant
/// digits is printed back as).
pub(crate) fn decimal_rational(value: f64) -> Option<BigRational> {
    if !value.is_finite() {
        return None;
    }
    let text = format!("{value:e}");
    let (mantissa, exponent) = text.split_once('e')?;
    let exponent: i64 = exponent.parse().ok()?;
    let negative = mantissa.starts_with('-');
    let mantissa = mantissa.trim_start_matches('-');
    let (int_part, frac_part) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits: BigInt = format!("{int_part}{frac_part}").parse().ok()?;
    let scale = exponent - frac_part.len() as i64;
    let ten = BigInt::from(10);
    let mut q = BigRational::from_integer(digits);
    if scale >= 0 {
        q *= BigRational::from_integer(num_traits::pow(ten, usize::try_from(scale).ok()?));
    } else {
        q /= BigRational::from_integer(num_traits::pow(ten, usize::try_from(-scale).ok()?));
    }
    Some(if negative { -q } else { q })
}

struct Evaluator<'a> {
    flat: &'a flat::Model,
}

impl Evaluator<'_> {
    fn eval(&self, expr: &Expression, depth: usize) -> Option<Value> {
        if depth > MAX_DEPTH {
            return None;
        }
        match expr {
            Expression::Literal { value, .. } => Some(match value {
                Literal::Real(v) => Value::Rational(decimal_rational(*v)?),
                Literal::Integer(i) => Value::Integer(*i),
                Literal::Boolean(b) => Value::Boolean(*b),
                Literal::String(s) => Value::String(s.clone()),
            }),
            Expression::VarRef {
                name, subscripts, ..
            } => {
                let base = self.reference(name.as_str(), depth)?;
                self.subscript(base, subscripts, depth)
            }
            Expression::Unary { op, rhs, .. } => {
                let a = self.eval(rhs, depth + 1)?;
                match op {
                    OpUnary::Minus | OpUnary::DotMinus => match a {
                        Value::Integer(i) => Some(Value::Integer(i.checked_neg()?)),
                        Value::Array(xs) => Some(Value::Array(
                            xs.into_iter()
                                .map(|x| Some(Value::Rational(-x.number()?)))
                                .collect::<Option<_>>()?,
                        )),
                        other => Some(Value::Rational(-other.number()?)),
                    },
                    OpUnary::Plus | OpUnary::DotPlus => Some(a),
                    OpUnary::Not => match a {
                        Value::Boolean(b) => Some(Value::Boolean(!b)),
                        _ => None,
                    },
                    OpUnary::Empty => None,
                }
            }
            Expression::Binary { op, lhs, rhs, .. } => {
                let a = self.eval(lhs, depth + 1)?;
                let b = self.eval(rhs, depth + 1)?;
                binary(op, a, b)
            }
            Expression::If {
                branches,
                else_branch,
                ..
            } => {
                for (cond, value) in branches {
                    match self.eval(cond, depth + 1)? {
                        Value::Boolean(true) => return self.eval(value, depth + 1),
                        Value::Boolean(false) => {}
                        _ => return None,
                    }
                }
                self.eval(else_branch, depth + 1)
            }
            Expression::Array { elements, .. } => Some(Value::Array(
                elements
                    .iter()
                    .map(|e| self.eval(e, depth + 1))
                    .collect::<Option<_>>()?,
            )),
            _ => None,
        }
    }

    fn reference(&self, name: &str, depth: usize) -> Option<Value> {
        if let Some(ordinal) = self.flat.enum_literal_ordinals.get(name) {
            return Some(Value::Enumeration(name.to_string(), *ordinal));
        }
        let var = self.flat.variables.get(&rumoca_core::VarName::new(name))?;
        if !matches!(
            var.variability,
            Variability::Parameter(_) | Variability::Constant(_)
        ) {
            return None;
        }
        self.eval(var.binding.as_ref()?, depth + 1)
    }

    fn subscript(&self, mut value: Value, subscripts: &[Subscript], depth: usize) -> Option<Value> {
        for sub in subscripts {
            let index = match sub {
                Subscript::Index { value, .. } => *value,
                Subscript::Expr { expr, .. } => self
                    .eval(expr, depth + 1)?
                    .ordinal()?
                    .to_integer()
                    .to_i64()?,
                Subscript::Colon { .. } => return None,
            };
            let Value::Array(mut xs) = value else {
                return None;
            };
            let k = usize::try_from(index.checked_sub(1)?).ok()?;
            if k >= xs.len() {
                return None;
            }
            value = xs.swap_remove(k);
        }
        Some(value)
    }
}

fn binary(op: &OpBinary, a: Value, b: Value) -> Option<Value> {
    use OpBinary::*;
    match op {
        Add | AddElem | Sub | SubElem | Mul | MulElem | Div | DivElem => arith(op, a, b),
        Exp | ExpElem => {
            let base = a.number()?;
            let exponent = b.number()?;
            if !exponent.is_integer() {
                return None;
            }
            let e = exponent.to_integer().to_i32()?;
            if base.is_zero() && e < 0 {
                return None;
            }
            Some(Value::Rational(num_traits::pow::Pow::pow(&base, e)))
        }
        Eq | Neq | Lt | Le | Gt | Ge => {
            let ordering = match (&a, &b) {
                (Value::Boolean(x), Value::Boolean(y)) => x.cmp(y),
                (Value::String(x), Value::String(y)) => x.cmp(y),
                _ => a.ordinal()?.cmp(&b.ordinal()?),
            };
            use std::cmp::Ordering::*;
            Some(Value::Boolean(match op {
                Eq => ordering == Equal,
                Neq => ordering != Equal,
                Lt => ordering == Less,
                Le => ordering != Greater,
                Gt => ordering == Greater,
                _ => ordering != Less,
            }))
        }
        And | Or => match (a, b) {
            (Value::Boolean(x), Value::Boolean(y)) => Some(Value::Boolean(if matches!(op, And) {
                x && y
            } else {
                x || y
            })),
            _ => None,
        },
        Empty | Assign => None,
    }
}

fn arith(op: &OpBinary, a: Value, b: Value) -> Option<Value> {
    use OpBinary::*;
    match (a, b) {
        (Value::Integer(x), Value::Integer(y)) if !matches!(op, Div | DivElem) => {
            Some(Value::Integer(match op {
                Add | AddElem => x.checked_add(y)?,
                Sub | SubElem => x.checked_sub(y)?,
                _ => x.checked_mul(y)?,
            }))
        }
        (Value::Array(xs), Value::Array(ys)) => {
            if xs.len() != ys.len() || matches!(op, Mul) {
                return None;
            }
            Some(Value::Array(
                xs.into_iter()
                    .zip(ys)
                    .map(|(x, y)| arith(op, x, y))
                    .collect::<Option<_>>()?,
            ))
        }
        (Value::Array(xs), y) => Some(Value::Array(
            xs.into_iter()
                .map(|x| arith(op, x, y.clone()))
                .collect::<Option<_>>()?,
        )),
        (x, Value::Array(ys)) if matches!(op, Mul | MulElem | Add | AddElem | Sub | SubElem) => {
            Some(Value::Array(
                ys.into_iter()
                    .map(|y| arith(op, x.clone(), y))
                    .collect::<Option<_>>()?,
            ))
        }
        (x, y) => {
            let (x, y) = (x.number()?, y.number()?);
            Some(Value::Rational(match op {
                Add | AddElem => x + y,
                Sub | SubElem => x - y,
                Mul | MulElem => x * y,
                _ => {
                    if y.is_zero() {
                        return None;
                    }
                    x / y
                }
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimal_literals_are_exact() {
        let q = |v| rational_text(&decimal_rational(v).unwrap());
        assert_eq!(q(0.1), "1/10");
        assert_eq!(q(9.80665), "196133/20000");
        assert_eq!(q(-0.2), "-1/5");
        assert_eq!(q(2.0), "2");
        assert_eq!(q(1e-5), "1/100000");
        assert_eq!(q(1.5e20), "150000000000000000000");
        assert_eq!(
            q(0.02166666666666667),
            "2166666666666667/100000000000000000"
        );
        assert!(decimal_rational(f64::NAN).is_none());
    }

    #[test]
    fn arithmetic_is_exact() {
        let r = |s: &str| {
            let (n, d) = s.split_once('/').unwrap_or((s, "1"));
            Value::Rational(BigRational::new(n.parse().unwrap(), d.parse().unwrap()))
        };
        assert_eq!(
            binary(&OpBinary::Div, r("3/25"), Value::Integer(2)),
            Some(r("3/50"))
        );
        assert_eq!(
            binary(&OpBinary::Exp, r("1/2"), Value::Integer(-2)),
            Some(r("4"))
        );
        assert_eq!(binary(&OpBinary::Div, r("1"), Value::Integer(0)), None);
        assert_eq!(
            binary(
                &OpBinary::Eq,
                Value::Enumeration("E.B".into(), 2),
                Value::Enumeration("E.B".into(), 2)
            ),
            Some(Value::Boolean(true))
        );
        assert_eq!(
            binary(
                &OpBinary::Add,
                Value::Array(vec![r("1"), r("2")]),
                Value::Array(vec![r("1/2"), r("1/2")])
            ),
            Some(Value::Array(vec![r("3/2"), r("5/2")]))
        );
    }
}
