//! Instance-local component replacements, applied before component expansion.

use crate::inheritance::{
    apply_redeclared_dimensions, redeclare_constrainedby_modifiers, validate_redeclaration,
};
use crate::{InstantiateContext, InstantiateError, InstantiateResult};
use rumoca_core::DefId;
use rumoca_ir_ast::{self as ast, AstIndexMap as IndexMap};
use std::borrow::Cow;

#[derive(Default)]
pub(crate) struct ComponentRedeclarations {
    by_def_id: IndexMap<DefId, ast::Component>,
    /// Redeclaration-carrying modifier arguments that a modification of an
    /// enclosing component passes on to one of its subcomponents
    /// (MLS §7.2/§7.3: `o(cl(redeclare C ctrl))` modifies `cl` with
    /// `redeclare C ctrl`). They become source modifiers of that subcomponent,
    /// so the redeclaration is applied when the subcomponent is instantiated,
    /// at any nesting depth.
    forwarded: IndexMap<DefId, Vec<SourceModifier>>,
}

/// One source modifier argument together with its prefixes (MLS §7.2).
#[derive(Clone, Debug)]
pub(crate) struct SourceModifier {
    pub(crate) expr: ast::Expression,
    pub(crate) prefixes: ast::ModifierArgPrefixes,
}

impl SourceModifier {
    fn carries_redeclare(&self) -> bool {
        self.prefixes.redeclare
            || crate::traversal_adapter::expression_contains_redeclare(&self.expr)
    }
}

/// Split a modification of a component into its target path and the
/// arguments of its class modification (MLS §7.2).
///
/// Accepted shapes: `c(args)`, the assignment form `c(args) = value`, and a
/// redeclaration `redeclare T c(args)` / `redeclare model M = T(args)`, whose
/// class modification belongs to the redeclared element.
pub(crate) fn class_modification_arguments(
    expr: &ast::Expression,
) -> Option<(
    &ast::ComponentReference,
    Vec<SourceModifier>,
    rumoca_core::Span,
)> {
    let (target, class_mod) = match expr {
        ast::Expression::ClassModification { target, .. } => (target, expr),
        ast::Expression::Binary {
            op: rumoca_core::OpBinary::Assign,
            lhs,
            ..
        } => match lhs.as_ref() {
            ast::Expression::ClassModification { target, .. } => (target, lhs.as_ref()),
            _ => return None,
        },
        ast::Expression::Modification { target, value, .. } => (target, value.as_ref()),
        _ => return None,
    };
    let ast::Expression::ClassModification {
        modifications,
        each_flags,
        final_flags,
        redeclare_flags,
        span,
        ..
    } = class_mod
    else {
        return None;
    };
    let flag = |flags: &[bool], index: usize| flags.get(index).copied().unwrap_or(false);
    let arguments = modifications
        .iter()
        .enumerate()
        .map(|(index, argument)| SourceModifier {
            expr: argument.clone(),
            prefixes: ast::ModifierArgPrefixes {
                each: flag(each_flags, index),
                final_: flag(final_flags, index),
                redeclare: flag(redeclare_flags, index),
            },
        })
        .collect();
    Some((target, arguments, *span))
}

/// The redeclaration-carrying arguments that the modification `expr` passes on
/// to the component named by `expr`'s target part `component_part`
/// (MLS §7.2/§7.3).
///
/// Only the arguments that are, or contain, a redeclaration are returned;
/// value modifications keep flowing through the modification environment.
/// When the target is dotted (`o.cl(redeclare C ctrl)` seen from `o`), the
/// arguments are re-wrapped in a class modification of the remaining path so
/// the next level forwards them again.
pub(crate) fn nested_redeclare_modifiers(
    expr: &ast::Expression,
    component_part: usize,
) -> Vec<SourceModifier> {
    let Some((target, arguments, span)) = class_modification_arguments(expr) else {
        return Vec::new();
    };
    let selected: Vec<SourceModifier> = arguments
        .into_iter()
        .filter(SourceModifier::carries_redeclare)
        .collect();
    let rest = target.parts.get(component_part + 1..).unwrap_or_default();
    if selected.is_empty() || rest.is_empty() {
        return selected;
    }
    let mut rest_target = target.clone();
    rest_target.parts = rest.to_vec();
    vec![SourceModifier {
        expr: ast::Expression::ClassModification {
            target: rest_target,
            each_flags: selected.iter().map(|m| m.prefixes.each).collect(),
            final_flags: selected.iter().map(|m| m.prefixes.final_).collect(),
            redeclare_flags: selected.iter().map(|m| m.prefixes.redeclare).collect(),
            modifications: selected.into_iter().map(|m| m.expr).collect(),
            span,
        },
        prefixes: ast::ModifierArgPrefixes::default(),
    }]
}

/// Append source modifier arguments to a component declaration, keeping the
/// parallel prefix metadata aligned (MLS §7.2). An argument already present
/// with the same prefixes is not repeated (extends modifications are merged
/// both per base and after the transitive merge).
pub(crate) fn append_source_modifiers(
    component: &mut ast::Component,
    modifiers: &[SourceModifier],
) {
    for modifier in modifiers {
        let duplicate = component
            .source_modifications
            .iter()
            .zip(&component.source_modification_redeclare_flags)
            .any(|(expr, redeclare)| {
                *expr == modifier.expr && *redeclare == modifier.prefixes.redeclare
            });
        if duplicate {
            continue;
        }
        component.source_modifications.push(modifier.expr.clone());
        component
            .source_modification_each_flags
            .push(modifier.prefixes.each);
        component
            .source_modification_final_flags
            .push(modifier.prefixes.final_);
        component
            .source_modification_redeclare_flags
            .push(modifier.prefixes.redeclare);
    }
}

/// Apply the modifiers of a class redeclaration `redeclare model M = T(args)`
/// to a component declared `M c(decl_args)` (MLS §7.3, §7.2.4).
///
/// The class modification is the inner one: an argument whose element the
/// declaration itself modifies yields to the declaration. Redeclaration-carrying
/// arguments become source modifiers of the component so instantiating it
/// applies them.
pub(crate) fn merge_class_redeclare_modifiers(
    component: &mut ast::Component,
    modifiers: &[SourceModifier],
) {
    for modifier in modifiers {
        let Some((name, value)) = modifier_element_value(modifier) else {
            continue;
        };
        if component.modifications.contains_key(&name) {
            continue;
        }
        if modifier.carries_redeclare() {
            append_source_modifiers(component, std::slice::from_ref(modifier));
        }
        if modifier.prefixes.each {
            component.each_modifications.insert(name.clone());
        }
        if modifier.prefixes.final_ {
            component.final_attributes.insert(name.clone());
        }
        component.modifications.insert(name, value);
    }
}

/// The modified element name and the value stored for it in
/// `Component::modifications`, normalized as the parser does for declaration
/// modifiers.
fn modifier_element_value(modifier: &SourceModifier) -> Option<(String, ast::Expression)> {
    let expr = &modifier.expr;
    match expr {
        ast::Expression::Modification { target, value, .. } => {
            let name = match target.parts.as_slice() {
                // MLS §7.3: a redeclaration's subscripts declare dimensions.
                [part] if modifier.prefixes.redeclare => part.ident.text.to_string(),
                _ => target.to_string(),
            };
            Some((name, value.as_ref().clone()))
        }
        ast::Expression::NamedArgument { name, value, .. } => {
            Some((name.text.to_string(), value.as_ref().clone()))
        }
        ast::Expression::ClassModification { target, .. } => {
            Some((target.to_string(), expr.clone()))
        }
        ast::Expression::Binary {
            op: rumoca_core::OpBinary::Assign,
            lhs,
            ..
        } => match lhs.as_ref() {
            ast::Expression::ClassModification { target, .. } => {
                Some((target.to_string(), expr.clone()))
            }
            _ => None,
        },
        _ => None,
    }
}

impl ComponentRedeclarations {
    /// Source modifier targets are instance-owned (MLS §7.2); bind them to the
    /// modified class's effective declarations before making a semantic map.
    pub(crate) fn from_component(
        tree: &ast::ClassTree,
        component: &ast::Component,
        target_class: &ast::ClassDef,
        parents: &IndexMap<String, ast::Component>,
        ctx: &mut InstantiateContext,
        imports: &[(String, String)],
    ) -> InstantiateResult<Self> {
        let mut result = Self::default();
        if !component
            .source_modification_redeclare_flags
            .contains(&true)
            && !has_unapplied_redeclare(component)
        {
            return Ok(result);
        }
        let template =
            crate::templates::get_or_compute_template(tree, target_class, &mut ctx.template_cache)?;
        let targets = &template.effective_components;
        for (modifier, redeclare) in component
            .source_modifications
            .iter()
            .zip(&component.source_modification_redeclare_flags)
        {
            if !redeclare {
                result.forward_nested(target_class, targets, modifier)?;
                continue;
            }
            let ast::Expression::Modification {
                target,
                value,
                span,
            } = modifier
            else {
                continue;
            };
            if target.parts.len() != 1 {
                continue;
            }
            let part = &target.parts[0];
            let Some(original) = targets.get(part.ident.text.as_ref()) else {
                // Class/package replacements have their own owner
                // (`extract_component_class_overrides`); anything else would
                // be dropped silently (MLS §7.3).
                require_nested_class_target(tree, target_class, part, *span)?;
                continue;
            };
            let Some(id) = original.def_id else {
                return Err(Box::new(InstantiateError::missing_resolved_identity(
                    original.name.clone(),
                    *span,
                )));
            };
            let mut replacement = replace_component_type(tree, original, value, *span)?;
            // `redeclare T c(sub(redeclare U x))`: the redeclaration's own
            // modifiers belong to the new declaration of `c`.
            append_source_modifiers(&mut replacement, &nested_redeclare_modifiers(modifier, 0));
            let replacement = replace_dimensions(replacement, part, tree, parents, ctx, imports)?;
            result.by_def_id.insert(id, replacement);
        }
        Ok(result)
    }

    /// Record the redeclarations a non-redeclare modifier `sub(...)` passes on
    /// to the subcomponent `sub` of the modified class (MLS §7.2/§7.3).
    fn forward_nested(
        &mut self,
        target_class: &ast::ClassDef,
        targets: &IndexMap<String, ast::Component>,
        modifier: &ast::Expression,
    ) -> InstantiateResult<()> {
        let forwarded = nested_redeclare_modifiers(modifier, 0);
        if forwarded.is_empty() {
            return Ok(());
        }
        let target = match modifier {
            ast::Expression::Binary { lhs, .. } => lhs.as_ref(),
            other => other,
        };
        let (ast::Expression::ClassModification { target, span, .. }
        | ast::Expression::Modification { target, span, .. }) = target
        else {
            return Ok(());
        };
        let Some(part) = target.parts.first() else {
            return Ok(());
        };
        let name = part.ident.text.as_ref();
        let Some(subcomponent) = targets.get(name) else {
            // MLS §7.3: a redeclaration must never be dropped silently.
            return Err(Box::new(InstantiateError::redeclare_error(
                name,
                format!(
                    "modification carrying a redeclaration names no component of `{}`",
                    target_class.name.text
                ),
                *span,
            )));
        };
        let Some(id) = subcomponent.def_id else {
            return Err(Box::new(InstantiateError::missing_resolved_identity(
                subcomponent.name.clone(),
                *span,
            )));
        };
        self.forwarded.entry(id).or_default().extend(forwarded);
        Ok(())
    }

    pub(crate) fn apply<'a>(
        &self,
        components: &'a IndexMap<String, ast::Component>,
    ) -> Cow<'a, IndexMap<String, ast::Component>> {
        if self.by_def_id.is_empty() && self.forwarded.is_empty() {
            return Cow::Borrowed(components);
        }
        let mut result = components.clone();
        for component in result.values_mut() {
            let Some(id) = component.def_id else {
                continue;
            };
            if let Some(replacement) = self.by_def_id.get(&id) {
                *component = replacement.clone();
            }
            if let Some(forwarded) = self.forwarded.get(&id) {
                append_source_modifiers(component, forwarded);
            }
        }
        Cow::Owned(result)
    }
}

fn require_nested_class_target(
    tree: &ast::ClassTree,
    target_class: &ast::ClassDef,
    part: &ast::ComponentRefPart,
    span: rumoca_core::Span,
) -> InstantiateResult<()> {
    let name = part.ident.text.as_ref();
    if crate::type_overrides::find_nested_class_in_hierarchy(tree, target_class, name).is_some() {
        return Ok(());
    }
    Err(Box::new(InstantiateError::redeclare_error(
        name,
        format!(
            "redeclared element is neither a component nor a class of `{}`",
            target_class.name.text
        ),
        span,
    )))
}

pub(crate) fn has_unapplied_redeclare(component: &ast::Component) -> bool {
    component.has_unapplied_redeclare
        || component
            .source_modifications
            .iter()
            .any(crate::traversal_adapter::expression_contains_redeclare)
}

fn replace_component_type(
    tree: &ast::ClassTree,
    original: &ast::Component,
    value: &ast::Expression,
    span: rumoca_core::Span,
) -> InstantiateResult<ast::Component> {
    let reference = match value {
        ast::Expression::ClassModification { target, .. } => target,
        ast::Expression::ComponentReference(reference) => reference,
        _ => {
            return Err(Box::new(InstantiateError::redeclare_error(
                &original.name,
                "component redeclaration has no resolved replacement type",
                span,
            )));
        }
    };
    let type_id = reference.target_def_id().ok_or_else(|| {
        Box::new(InstantiateError::missing_resolved_identity(
            reference.to_string(),
            span,
        ))
    })?;
    let type_name = tree.def_map.get(&type_id).ok_or_else(|| {
        Box::new(InstantiateError::missing_resolved_identity(
            reference.to_string(),
            span,
        ))
    })?;
    validate_redeclaration(tree, original, &original.name, Some(type_name), span)?;
    let mut replacement = original.clone();
    replacement.type_def_id = Some(type_id);
    replacement.type_name = ast::Name::from_string(type_name);
    replacement.type_name.def_id = Some(type_id);
    replacement.redeclared_by_modification = true;
    redeclare_constrainedby_modifiers(&mut replacement);
    Ok(replacement)
}

fn replace_dimensions(
    mut component: ast::Component,
    target: &ast::ComponentRefPart,
    tree: &ast::ClassTree,
    parents: &IndexMap<String, ast::Component>,
    ctx: &InstantiateContext,
    imports: &[(String, String)],
) -> InstantiateResult<ast::Component> {
    let Some(subscripts) = target.subs.as_ref().filter(|subs| !subs.is_empty()) else {
        return Ok(component);
    };
    let qualified = crate::dims::qualify_shape_subscripts_imports(tree, subscripts, imports);
    let mut dimensions = Vec::with_capacity(qualified.len());
    for subscript in qualified {
        let resolved = match subscript {
            ast::Subscript::Expression(expression) => {
                let value = rumoca_eval_ast::eval_instantiate::try_eval_integer_shape_expr(
                    &expression,
                    ctx.mod_env(),
                    parents,
                    tree,
                    crate::inheritance::resolve_effective_components_for_eval,
                )
                .ok_or_else(|| {
                    Box::new(InstantiateError::structural_param_error(
                        &component.name,
                        "cannot prove redeclared dimensions in the enclosing scope",
                        expression.span(),
                    ))
                })?;
                let dimension_type = matches!(&expression,
                    ast::Expression::ComponentReference(reference)
                    if reference.target_def_id().and_then(|id| tree.get_class_by_def_id(id)).is_some()
                        || ast::Subscript::Expression(expression.clone()).literal_dimension().is_some());
                if dimension_type {
                    ast::Subscript::Expression(expression)
                } else {
                    ast::Subscript::Expression(ast::Expression::Terminal {
                        terminal_type: ast::TerminalType::UnsignedInteger,
                        token: rumoca_core::Token {
                            text: value.to_string().into(),
                            ..Default::default()
                        },
                        span: expression.span(),
                    })
                }
            }
            other => other,
        };
        dimensions.push(resolved);
    }
    apply_redeclared_dimensions(&mut component, &dimensions);
    Ok(component)
}
