use super::*;

pub(super) fn extract_modification_target(expr: &ast::Expression) -> Option<String> {
    match expr {
        ast::Expression::Modification { target, .. }
        | ast::Expression::ClassModification { target, .. } => {
            target.parts.first().map(|p| p.ident.text.to_string())
        }
        // For named arguments like `x = value`, extract the name
        ast::Expression::NamedArgument { name, .. } => Some(name.text.to_string()),
        _ => None,
    }
}

pub(super) fn extract_extend_modification_target(
    extend: &ast::Extend,
    expr: &ast::Expression,
) -> Option<String> {
    let target = match expr {
        ast::Expression::Modification { target, .. }
        | ast::Expression::ClassModification { target, .. } => target,
        ast::Expression::NamedArgument { name, .. } => return Some(name.text.to_string()),
        _ => return None,
    };
    extend_relative_component_target(extend, target)
}

pub(super) fn extend_relative_component_target(
    extend: &ast::Extend,
    target: &ast::ComponentReference,
) -> Option<String> {
    let target_parts = target
        .parts
        .iter()
        .map(|part| part.ident.text.as_ref())
        .collect::<Vec<_>>();
    let first = target_parts.first()?.to_string();
    let base_parts = extend
        .base_name
        .name
        .iter()
        .map(|token| token.text.to_string())
        .collect::<Vec<_>>();
    let base_part_refs = base_parts.iter().map(String::as_str).collect::<Vec<_>>();

    if let Some(next_idx) = target_parts
        .windows(base_part_refs.len())
        .position(|window| window == base_part_refs.as_slice())
        .map(|idx| idx + base_part_refs.len())
        && next_idx < target_parts.len()
    {
        return Some(target_parts[next_idx].to_string());
    }

    if let Some(base_leaf) = base_part_refs.last()
        && let Some(next_idx) = target_parts
            .iter()
            .position(|part| part == base_leaf)
            .map(|idx| idx + 1)
        && next_idx < target_parts.len()
    {
        return Some(target_parts[next_idx].to_string());
    }

    Some(first)
}

/// Extract the value from a modification expression.
///
/// MLS §7.2: Modifications can override component bindings.
/// Handles forms like:
/// - `extends Foo(n=2)` -> returns Literal(2)
/// - `extends Foo(final n=2)` -> returns Literal(2)
/// - `SomeType x(start=0)` -> returns Literal(0)
///
/// Returns None if no value can be extracted.
pub(super) fn extract_modification_value(expr: &ast::Expression) -> Option<ast::Expression> {
    let value = match expr {
        ast::Expression::Modification { value, .. } => Some(value),
        ast::Expression::NamedArgument { value, .. } => Some(value),
        _ => None,
    }?;

    // Don't return Empty values
    if matches!(value.as_ref(), ast::Expression::Empty { .. }) {
        None
    } else {
        Some(value.as_ref().clone())
    }
}

/// Try to extract a value modification for a component from an extends modification.
///
/// MLS §7.2: Value modifications in extends clauses override inherited bindings.
/// Returns Some((name, value)) if this modification applies to a component in the class.
pub(super) fn try_extract_value_modification(
    modification: &ast::ExtendModification,
    extend: &ast::Extend,
    class: &ast::ClassDef,
) -> Option<(String, ast::Expression, bool)> {
    // Only non-redeclare modifications can be value modifications
    if modification.redeclare {
        return None;
    }
    let target_name = extract_extend_modification_target(extend, &modification.expr)?;
    // Only apply if the base class has this component
    if !class.components.contains_key(&target_name) {
        return None;
    }
    let value = extract_modification_value(&modification.expr)?;
    Some((target_name, value, modification.final_))
}

/// Extract a value modification target/value from an extends modification without
/// constraining the target to immediate base-class local components.
///
/// This is used after inherited components are merged so modifications can apply
/// to transitively inherited members (MLS §7.2), e.g. `extends Mid(a(x=2))`
/// when `a` is declared in a grandparent class.
pub(super) fn try_extract_value_modification_any(
    modification: &ast::ExtendModification,
    extend: &ast::Extend,
) -> Option<(String, ast::Expression, bool)> {
    if modification.redeclare {
        return None;
    }
    let target_name = extract_extend_modification_target(extend, &modification.expr)?;
    let value = extract_modification_value(&modification.expr)?;
    // Nested class modifications are merged separately.
    if matches!(value, ast::Expression::ClassModification { .. }) {
        return None;
    }
    Some((target_name, value, modification.final_))
}

/// Extract the new type from a redeclaration modification.
///
/// Redeclarations can have forms like:
/// - `redeclare model M = NewM` -> returns "NewM"
/// - `redeclare Real x` -> returns "Real"
/// - `redeclare type T = Integer` -> returns "Integer"
/// - `redeclare TransientData.CellData cellData` -> returns "TransientData.CellData"
///
/// Returns None if the new type cannot be determined from the expression.
pub(super) fn extract_redeclare_type(expr: &ast::Expression) -> Option<String> {
    match expr {
        // Type assignment: `redeclare model M = NewM` or `redeclare type T = Integer`
        // Also handles: `redeclare TransientData.CellData cellData` where value is ClassModification
        ast::Expression::Modification { value, .. } => {
            // The value might be a component reference to the new type
            if let ast::Expression::ComponentReference(comp_ref) = value.as_ref() {
                return Some(comp_ref.to_string());
            }
            // Or it might be a class modification with the type as target
            // This handles: `Modification { target: cellData, value: ClassModification { target: TypeName, ... } }`
            if let ast::Expression::ClassModification { target, .. } = value.as_ref() {
                return Some(target.to_string());
            }
            None
        }
        // Class modification with type: might have type info in the modification
        ast::Expression::ClassModification { target, .. } => {
            // For class modifications like `redeclare Real x(...)`, the target itself is the type
            // This is a simplified extraction; full parsing would need access to component decl
            Some(target.to_string())
        }
        // Named argument: `redeclare type T = Integer` where value is the new type
        ast::Expression::NamedArgument { value, .. } => {
            if let ast::Expression::ComponentReference(comp_ref) = value.as_ref() {
                return Some(comp_ref.to_string());
            }
            None
        }
        _ => None,
    }
}

/// Give a redeclared component its new type (MLS §7.3) and activate the
/// constraining-clause modifiers that now apply to it (MLS §7.3.2).
pub(super) fn apply_redeclared_type(
    tree: &ast::ClassTree,
    comp: &mut ast::Component,
    new_type_name: &str,
) {
    comp.type_name = rumoca_ir_ast::Name::from_string(new_type_name);
    comp.type_def_id = tree.name_map.get(new_type_name).copied().or_else(|| {
        // Try with shorter name (last segment) for unqualified lookups
        let short_name = path_utils::class_name_leaf(new_type_name);
        tree.name_map.get(short_name).copied()
    });
    redeclare_constrainedby_modifiers(comp);
}

/// Apply the redeclarations of `extends Base(...)` that target elements `Base`
/// itself inherits (MLS §7.3, §7.1).
///
/// [`merge_class_content`] handles the elements declared directly in `Base`;
/// once `Base`'s own inherited content is merged, the remaining targets are
/// available here. A redeclaration whose target is no element of `Base` is an
/// error: it must never be dropped silently.
pub(super) fn apply_transitive_redeclarations(
    tree: &ast::ClassTree,
    target: &mut InheritedContent,
    base_class: &ast::ClassDef,
    extend: &ast::Extend,
) -> InstantiateResult<()> {
    let extend_span = location_to_span(&extend.location, &tree.source_map, "extends clause")?;
    for modification in &extend.modifications {
        if !modification.redeclare {
            if enclosing_component_of_nested_redeclare(modification).is_some()
                && let Some(enclosing) =
                    extract_extend_modification_target(extend, &modification.expr)
                && !target.components.contains_key(&enclosing)
            {
                return Err(Box::new(InstantiateError::redeclare_error(
                    &enclosing,
                    format!(
                        "modification carrying a redeclaration names no component of `{}`",
                        base_class.name.text
                    ),
                    modification.expr.span(),
                )));
            }
            continue;
        }
        let Some((target_name, _)) = redeclare_target_value(modification) else {
            continue;
        };
        if base_class.components.contains_key(target_name) {
            continue;
        }
        let span = redeclare_target_span(tree, target_name, modification, extend_span)?;
        if let Some(component) = target.components.get_mut(target_name) {
            let new_type = extract_redeclare_type_qualified(&modification.expr, tree);
            validate_redeclaration(tree, component, target_name, new_type.as_deref(), span)?;
            component.redeclared_by_modification = true;
            if let Some(dims) = redeclared_dimensions(modification) {
                apply_redeclared_dimensions(component, &dims);
            }
            if let Some(new_type_name) = new_type {
                apply_redeclared_type(tree, component, &new_type_name);
            }
            continue;
        }
        // Nested classes are validated by `collect_redeclarations`.
        if find_nested_class_in_hierarchy(tree, base_class, target_name).is_some() {
            continue;
        }
        return Err(Box::new(InstantiateError::redeclare_error(
            target_name,
            format!(
                "redeclared element is neither a component nor a class of `{}`",
                base_class.name.text
            ),
            span,
        )));
    }
    Ok(())
}

/// For a dotted extends class modification `c.rest(args)` of the inherited
/// component `c`, the class modification `rest(args)` it applies to `c`.
pub(super) fn dotted_extend_modification_remainder(
    expr: &ast::Expression,
    component: &str,
) -> Option<ast::Expression> {
    let ast::Expression::ClassModification { target, .. } = expr else {
        return None;
    };
    let component_part = extend_modification_component_part(expr, component);
    let rest = target.parts.get(component_part + 1..)?;
    if rest.is_empty() {
        return None;
    }
    let mut rest_expr = expr.clone();
    if let ast::Expression::ClassModification { target, .. } = &mut rest_expr {
        target.parts = rest.to_vec();
    }
    Some(rest_expr)
}

/// Index of the inherited component `component` within an extends
/// modification's target path (normally the first part).
pub(super) fn extend_modification_component_part(expr: &ast::Expression, component: &str) -> usize {
    let target = match expr {
        ast::Expression::Binary { lhs, .. } => lhs.as_ref(),
        other => other,
    };
    let (ast::Expression::ClassModification { target, .. }
    | ast::Expression::Modification { target, .. }) = target
    else {
        return 0;
    };
    target
        .parts
        .iter()
        .position(|part| part.ident.text.as_ref() == component)
        .unwrap_or(0)
}
