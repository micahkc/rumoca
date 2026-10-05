//! Vendor-specific annotations (MLS §18.1) preserved through the pipeline.
//!
//! An annotation entry whose name starts with `__` belongs to a tool vendor
//! (`__NameOfVendor(...)`). The compiler assigns it no semantics; it records
//! the modification tree as plain data so downstream consumers (templates,
//! external tools) can read it. See SPEC_0022 ANN-018.

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

/// One value of a vendor annotation modification tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum VendorAnnotationValue {
    /// `true` / `false`, or a bare element name / empty modification.
    Boolean(bool),
    /// An unsigned integer literal, possibly negated.
    Integer(i64),
    /// A real literal, possibly negated.
    Real(f64),
    /// A string literal, a component reference (dotted name), or the source
    /// text of any other expression.
    String(String),
    /// An array constructor `{a, b, ...}`.
    List(Vec<VendorAnnotationValue>),
    /// A class modification `name(a = ..., b(...))`.
    Object(VendorAnnotations),
}

/// Vendor annotation entries keyed by their (dotted) modification name, in
/// source order.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VendorAnnotations(IndexMap<String, VendorAnnotationValue>);

impl VendorAnnotations {
    /// An empty set of entries.
    pub fn new() -> Self {
        Self::default()
    }

    /// True when no entry is recorded.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Number of entries.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Record `value` under `name`; a later entry with the same name replaces
    /// the earlier one, keeping its position.
    pub fn insert(&mut self, name: String, value: VendorAnnotationValue) {
        self.0.insert(name, value);
    }

    /// The entry recorded under `name`.
    pub fn get(&self, name: &str) -> Option<&VendorAnnotationValue> {
        self.0.get(name)
    }

    /// Entries in source order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &VendorAnnotationValue)> {
        self.0.iter().map(|(name, value)| (name.as_str(), value))
    }
}

/// True when an annotation entry name designates a vendor annotation.
pub fn is_vendor_annotation_name(name: &str) -> bool {
    name.starts_with("__")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_keeps_source_order_and_replaces_duplicates() {
        let mut annotations = VendorAnnotations::new();
        annotations.insert("__B".into(), VendorAnnotationValue::Integer(1));
        annotations.insert("__A".into(), VendorAnnotationValue::Boolean(true));
        annotations.insert("__B".into(), VendorAnnotationValue::Integer(2));
        let names: Vec<_> = annotations.iter().map(|(name, _)| name).collect();
        assert_eq!(names, ["__B", "__A"]);
        assert_eq!(
            annotations.get("__B"),
            Some(&VendorAnnotationValue::Integer(2))
        );
        assert!(is_vendor_annotation_name("__Dynacert"));
        assert!(!is_vendor_annotation_name("Evaluate"));
    }
}
