//! Per-item expansion of a `[[files]]` entry (`each = "function"`).
//!
//! A plain entry renders one product file. An `each` entry renders one file
//! per item of a template-context collection, with that item bound to a
//! context name in both the output path and the template. The binding is a
//! `{% set %}` prefix on the template source, so every render path that
//! renders a template string honors it without a second context schema, and
//! the items are exactly the ones the template context exposes.

use anyhow::{Context, Result};
use serde::Deserialize;

use super::TargetFile;

/// Collection an `each` `[[files]]` entry renders one file per item of.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum TargetFileEach {
    /// Every entry of `dae.functions`, bound to `function`.
    Function,
}

impl TargetFileEach {
    fn count_template(self) -> &'static str {
        match self {
            Self::Function => "{{ dae.functions | length }}",
        }
    }

    fn binding(self, index: usize) -> String {
        match self {
            Self::Function => format!("{{% set function = dae.functions[{index}] %}}"),
        }
    }
}

/// The template prefixes one `[[files]]` entry renders with: a single empty
/// prefix for a plain entry, one item binding per item for an `each` entry
/// (none when the collection is empty).
///
/// `render` renders a template string against the same context the entry's
/// own templates see.
pub fn target_file_bindings(
    file: &TargetFile,
    render: impl FnOnce(&str) -> Result<String>,
) -> Result<Vec<String>> {
    let Some(each) = file.each else {
        return Ok(vec![String::new()]);
    };
    let count = render(each.count_template())?;
    let count: usize = count
        .trim()
        .parse()
        .with_context(|| format!("count `each` items for target file '{}'", file.path))?;
    Ok((0..count).map(|index| each.binding(index)).collect())
}

/// `source` with an item binding in front (borrowed when there is none).
pub fn bind_template<'a>(binding: &str, source: &'a str) -> std::borrow::Cow<'a, str> {
    if binding.is_empty() {
        std::borrow::Cow::Borrowed(source)
    } else {
        std::borrow::Cow::Owned(format!("{binding}{source}"))
    }
}
