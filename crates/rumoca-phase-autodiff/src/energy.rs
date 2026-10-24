//! The energy balance channel (energy balance proposal): `annotation(__rumoca(Energy(...)))`
//! on a model or block expands, before flattening, into one quadrature state
//! and one residual, both ordinary Modelica.
//!
//! The annotation's arguments are copied as source text, so the generated
//! equations read exactly what the author wrote, in the annotated class's
//! scope.

use rumoca_ir_ast as ast;

use crate::refusal::{Refusable, Refusal, Rule, Site};

/// The vendor annotation that carries `Energy(...)`.
const VENDOR: &str = "__rumoca";
/// The construct inside it.
pub(crate) const SURFACE: &str = "Energy";
/// The generated quadrature state: `H(0) + integral of (supply - dissipation)`.
pub(crate) const LEDGER: &str = "energy_ledger";
/// The generated residual: `H(t) - H(0) - integral of (supply - dissipation)`.
pub(crate) const RESIDUAL: &str = "energy_residual";

/// Whether a source can carry an energy annotation; a cheap scan that lets a
/// file without one skip the parse.
pub(crate) fn may_expand(source: &str) -> bool {
    source.contains(VENDOR) && source.contains(SURFACE)
}

/// One annotated class: where its expansion goes and what it says.
struct Balance {
    /// Byte offset of the class's `annotation` keyword, before which the
    /// generated elements are inserted (an annotation ends a composition).
    insert_at: usize,
    stored: String,
    supply: String,
    dissipation: String,
}

/// Expand every energy annotation in `source`; a source with none is returned
/// unchanged.
pub(crate) fn expand(
    source: &str,
    definition: &ast::StoredDefinition,
    file: &str,
) -> Refusable<String> {
    let mut balances = Vec::new();
    for class in definition.classes.values() {
        collect(source, class, file, &mut balances)?;
    }
    balances.sort_by_key(|balance| std::cmp::Reverse(balance.insert_at));
    let mut expanded = source.to_string();
    for balance in &balances {
        expanded.insert_str(balance.insert_at, &generated_text(balance));
    }
    Ok(expanded)
}

fn collect(
    source: &str,
    class: &ast::ClassDef,
    file: &str,
    balances: &mut Vec<Balance>,
) -> Refusable<()> {
    if let Some(balance) = balance_of(source, class, file)? {
        balances.push(balance);
    }
    for nested in class.classes.values() {
        collect(source, nested, file, balances)?;
    }
    Ok(())
}

/// The one `Energy(...)` of a class's own annotation, checked (EN-R1..R4).
fn balance_of(source: &str, class: &ast::ClassDef, file: &str) -> Refusable<Option<Balance>> {
    let found: Vec<&ast::Expression> = class
        .annotation
        .iter()
        .filter_map(vendor_arguments)
        .flatten()
        .filter(|expression| construct_name(expression) == Some(SURFACE))
        .collect();
    let Some(energy) = found.first() else {
        return Ok(None);
    };
    let site = Site::at(file, energy.get_location());
    if found.len() > 1 {
        return Err(Refusal::new(
            Rule::EnergyRepeated,
            site,
            "a class annotation states Energy(...) once",
        ));
    }
    if !matches!(
        class.class_type,
        rumoca_core::ClassType::Model | rumoca_core::ClassType::Block
    ) {
        return Err(Refusal::new(
            Rule::EnergyClass,
            site,
            format!(
                "Energy(...) annotates a model or block, not a {}",
                class.class_type.as_str()
            ),
        ));
    }
    for generated in [LEDGER, RESIDUAL] {
        if class.components.contains_key(generated) || class.classes.contains_key(generated) {
            return Err(Refusal::new(
                Rule::EnergyNameCollision,
                site,
                format!(
                    "`{generated}` is declared here and is also the name the expansion generates"
                ),
            ));
        }
    }
    let arguments = arguments(source, energy, &site)?;
    let insert_at = annotation_keyword(source, class).ok_or_else(|| {
        Refusal::new(
            Rule::EnergyForm,
            site.clone(),
            "the class annotation has no source position",
        )
    })?;
    Ok(Some(Balance {
        insert_at,
        stored: arguments.stored,
        supply: arguments.supply.unwrap_or_else(|| "0".to_owned()),
        dissipation: arguments.dissipation.unwrap_or_else(|| "0".to_owned()),
    }))
}

/// The modifications inside `__rumoca(...)`, if this annotation entry is one.
fn vendor_arguments(expression: &ast::Expression) -> Option<&Vec<ast::Expression>> {
    match expression {
        ast::Expression::ClassModification {
            target,
            modifications,
            ..
        } if last_ident(target) == Some(VENDOR) => Some(modifications),
        ast::Expression::FunctionCall { comp, args, .. } if last_ident(comp) == Some(VENDOR) => {
            Some(args)
        }
        _ => None,
    }
}

/// The construct name of a vendor annotation entry: `Energy` in `Energy(...)`.
fn construct_name(expression: &ast::Expression) -> Option<&str> {
    match expression {
        ast::Expression::ClassModification { target, .. } => last_ident(target),
        ast::Expression::FunctionCall { comp, .. } => last_ident(comp),
        ast::Expression::Modification { target, .. } => last_ident(target),
        ast::Expression::ComponentReference(reference) => last_ident(reference),
        _ => None,
    }
}

fn last_ident(reference: &ast::ComponentReference) -> Option<&str> {
    reference.parts.last().map(|part| part.ident.text.as_ref())
}

#[derive(Default)]
struct Arguments {
    stored: String,
    supply: Option<String>,
    dissipation: Option<String>,
}

/// Read `stored`, `supply`, and `dissipation` (EN-S2, EN-R1).
fn arguments(source: &str, energy: &ast::Expression, site: &Site) -> Refusable<Arguments> {
    let modifications = match energy {
        ast::Expression::ClassModification { modifications, .. } => modifications.as_slice(),
        ast::Expression::FunctionCall { args, .. } => args.as_slice(),
        _ => &[],
    };
    let form = |detail: String| Refusal::new(Rule::EnergyForm, site.clone(), detail);
    let mut stored = None;
    let mut read = Arguments::default();
    for modification in modifications {
        let (name, name_end) = named_argument(modification)
            .ok_or_else(|| form("Energy(...) takes named arguments only".to_owned()))?;
        let text = argument_text(source, name_end)
            .ok_or_else(|| form(format!("Energy argument `{name}` has no readable value")))?;
        let slot = match name {
            "stored" => &mut stored,
            "supply" => &mut read.supply,
            "dissipation" => &mut read.dissipation,
            other => {
                return Err(form(format!(
                    "Energy has no argument `{other}`; it takes stored, supply, dissipation"
                )));
            }
        };
        if slot.replace(text).is_some() {
            return Err(form(format!("Energy argument `{name}` is given twice")));
        }
    }
    read.stored = stored.ok_or_else(|| form("Energy(...) requires `stored`".to_owned()))?;
    Ok(read)
}

/// A `name = value` argument's name and the byte offset just after the name.
fn named_argument(expression: &ast::Expression) -> Option<(&str, usize)> {
    match expression {
        ast::Expression::Modification { target, .. } if target.parts.len() == 1 => {
            let ident = &target.parts[0].ident;
            Some((ident.text.as_ref(), ident.location.end as usize))
        }
        ast::Expression::NamedArgument { name, .. } => {
            Some((name.text.as_ref(), name.location.end as usize))
        }
        _ => None,
    }
}

/// The value text after `name =` up to the argument's closing `,` or `)`,
/// nesting-aware, trimmed.
fn argument_text(source: &str, name_end: usize) -> Option<String> {
    let rest = source.get(name_end..)?;
    let value = rest.trim_start().strip_prefix('=')?;
    let mut depth = 0usize;
    let mut in_string = false;
    for (offset, character) in value.char_indices() {
        match character {
            '"' => in_string = !in_string,
            _ if in_string => {}
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' if depth == 0 => return non_empty(&value[..offset]),
            ')' | ']' | '}' => depth -= 1,
            ',' if depth == 0 => return non_empty(&value[..offset]),
            _ => {}
        }
    }
    None
}

fn non_empty(text: &str) -> Option<String> {
    let trimmed = text.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

/// Byte offset of the `annotation` keyword opening a class's own annotation.
fn annotation_keyword(source: &str, class: &ast::ClassDef) -> Option<usize> {
    let first = class
        .annotation
        .iter()
        .filter_map(|entry| entry.get_location())
        .map(|location| location.start as usize)
        .min()?;
    source.get(..first)?.rfind("annotation")
}

fn generated_text(balance: &Balance) -> String {
    let Balance {
        stored,
        supply,
        dissipation,
        ..
    } = balance;
    format!(
        "public\n  \
         Real {LEDGER} \"H(0) + integral of (supply - dissipation), from the Energy annotation\";\n  \
         Real {RESIDUAL} \"H(t) - H(0) - integral of (supply - dissipation), from the Energy annotation\";\n\
         initial equation\n  \
         {LEDGER} = ({stored});\n\
         equation\n  \
         der({LEDGER}) = ({supply}) - ({dissipation});\n  \
         {RESIDUAL} = ({stored}) - {LEDGER};\n  "
    )
}
