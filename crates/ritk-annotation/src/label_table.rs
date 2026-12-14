//! Label table for segmentation overlays.
//!
//! # Mathematical Specification
//!
//! A label table T is a partial function T: N -> LabelEntry, where each entry
//! carries a display name, RGBA color, and visibility flag. The domain of T
//! is the set of active label IDs. The ID 0 is conventionally reserved for
//! the background label; the table may but need not include it.
//!
//! # Invariants
//! - Label IDs within a table are unique.
//! -  returns min { k in N | k not in dom(T) }, guaranteed >= 1
//!    (so auto-assigned IDs never collide with existing entries).

use super::color::RgbaBytes;
use super::error::AnnotationError;
use super::overlay::Visibility;
use super::palette::{default_label_color, default_label_name};
use super::types::LabelId;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;

/// A single entry in a label table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LabelEntry {
    /// Unique label identifier. 0 is conventionally the background.
    pub id: LabelId,
    /// Human-readable name (e.g., Left Ventricle).
    pub name: String,
    /// RGBA color \[R, G, B, A\] each in \[0, 255\].
    pub color: RgbaBytes,
    /// Whether this label is currently visible in overlays.
    pub visible: Visibility,
}

impl LabelEntry {
    /// Construct a new fully-visible label entry.
    pub fn new(id: impl Into<LabelId>, name: impl Into<String>, color: RgbaBytes) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            color,
            visible: Visibility::Visible,
        }
    }

    /// Visible entry with the default name and color for `id`.
    pub fn placeholder(id: LabelId) -> Self {
        Self::new(id, default_label_name(id), default_label_color(id))
    }
}

/// Ordered collection of segmentation labels.
///
/// Invariant: all entries have distinct IDs.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LabelTable {
    entries: Vec<LabelEntry>,
}

impl LabelTable {
    /// Construct an empty label table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a visible label entry.
    ///
    /// # Errors
    ///
    /// [`AnnotationError::DuplicateLabel`] when the table already holds `id`.
    pub fn add_label(
        &mut self,
        id: impl Into<LabelId>,
        name: impl Into<String>,
        color: RgbaBytes,
    ) -> Result<(), AnnotationError> {
        let id = id.into();
        if self.entries.iter().any(|e| e.id == id) {
            return Err(AnnotationError::DuplicateLabel { id });
        }
        self.entries.push(LabelEntry::new(id, name, color));
        Ok(())
    }

    /// Append a placeholder entry for every foreground ID in `ids` that the
    /// table lacks, in the order given. Supplied entries and background are
    /// left alone, and repeated IDs are added once. Returns the number added.
    ///
    /// Runs in expected O(n + m) time for n entries and m IDs.
    pub fn fill_missing(&mut self, ids: impl IntoIterator<Item = LabelId>) -> usize {
        let mut known: std::collections::HashSet<LabelId> =
            self.entries.iter().map(|e| e.id).collect();
        let before = self.entries.len();
        for id in ids {
            if id != LabelId::BACKGROUND && known.insert(id) {
                self.entries.push(LabelEntry::placeholder(id));
            }
        }
        self.entries.len() - before
    }

    /// Remove the label with the given ID. Returns true if the label was present.
    pub fn remove_label(&mut self, id: impl Into<LabelId>) -> bool {
        let id = id.into();
        let before = self.entries.len();
        self.entries.retain(|e| e.id != id);
        self.entries.len() < before
    }

    /// Return a reference to the entry with the given ID, or None if absent.
    pub fn get_label(&self, id: impl Into<LabelId>) -> Option<&LabelEntry> {
        let id = id.into();
        self.entries.iter().find(|e| e.id == id)
    }

    /// Return the entry for `id`, or its default placeholder ("Label N" with the
    /// shared palette colour) when the table has none. Exporters use this so an
    /// unlisted label is named and coloured the same way everywhere.
    pub fn entry_or_placeholder(&self, id: impl Into<LabelId>) -> Cow<'_, LabelEntry> {
        let id = id.into();
        self.get_label(id)
            .map_or_else(|| Cow::Owned(LabelEntry::placeholder(id)), Cow::Borrowed)
    }

    /// Return a mutable reference to the entry with the given ID, or None if absent.
    pub fn get_label_mut(&mut self, id: impl Into<LabelId>) -> Option<&mut LabelEntry> {
        let id = id.into();
        self.entries.iter_mut().find(|e| e.id == id)
    }

    /// View all entries in insertion order.
    pub fn entries(&self) -> &[LabelEntry] {
        &self.entries
    }

    /// Set the visibility of the label with id. Returns false if the ID is not present.
    pub fn set_visibility(&mut self, id: impl Into<LabelId>, visible: Visibility) -> bool {
        let id = id.into();
        match self.get_label_mut(id) {
            Some(e) => {
                e.visible = visible;
                true
            }
            None => false,
        }
    }

    /// Number of labels in the table.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True if the table contains no labels.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Return the smallest positive integer not already used as a label ID.
    ///
    /// Guarantees: result >= 1, result not in { e.id | e in entries }.
    ///
    /// Among 1..=n+1 at least one ID is absent from n entries. Mark only
    /// 1..=n and use n+1 when all are occupied. This costs O(n) time and
    /// space even if the largest imported ID is the maximum identifier.
    ///
    /// # Panics
    /// Panics if every positive label identifier is already present.
    pub fn next_free_id(&self) -> LabelId {
        let mut taken = vec![false; self.entries.len()];
        for entry in &self.entries {
            if let Ok(id) = usize::try_from(entry.id.0)
                && let Some(slot) = id.checked_sub(1).and_then(|i| taken.get_mut(i))
            {
                *slot = true;
            }
        }
        let gap = taken.iter().position(|&used| !used).unwrap_or(taken.len());
        LabelId(u32::try_from(gap + 1).expect("all positive label identifiers are taken"))
    }
}

#[cfg(test)]
#[path = "tests_label_table.rs"]
mod tests;
