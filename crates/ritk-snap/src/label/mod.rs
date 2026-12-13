//! Viewer-side segmentation label editing.
//!
//! This module is the `ritk-snap` application boundary for interactive label
//! editing. It composes the canonical annotation primitives from `ritk-annotation`
//! instead of duplicating label-map storage, label-table metadata, or undo/redo
//! history inside the viewer crate.
//!
//! # Specification
//!
//! A paint operation applies one label value to the discrete ball
//! `B(c, r) = { p in Z3 | ||p - c||_2^2 <= r^2 }` intersected with the label
//! map domain. Erase is the same operation with label `0`.
//!
//! # Invariants
//! - One live map represents the initial state plus all applied edits.
//!   History retains changed voxels and metadata, never a map reference.
//! - `active_label_id != 0` and exists in the current map's `LabelTable`.
//! - A no-op paint/erase does not create a new undo history entry.
//! - Out-of-bounds brush centers are rejected before touching the label map.

use ritk_annotation::{AnnotationError, LabelId, LabelMap, LabelTable, UndoRedoStack};
use ritk_annotation::{RgbaBytes, Visibility};

mod history;
use history::{Edit, VoxelChange};

const DEFAULT_LABEL_ID: LabelId = LabelId(1);
const DEFAULT_LABEL_NAME: &str = "Label 1";
const DEFAULT_LABEL_COLOR: RgbaBytes = RgbaBytes([255, 0, 0, 180]);

/// Application-level segmentation editor for a single 3-D label map.
#[derive(Debug, Clone)]
pub struct LabelEditor {
    map: LabelMap,
    history: UndoRedoStack<Option<Edit>>,
    stroke: Option<Vec<VoxelChange>>,
    active_label_id: LabelId,
}

impl LabelEditor {
    /// Construct an editor with a background-filled label map and default label.
    pub fn new(shape: [usize; 3]) -> Self {
        Self::start(
            LabelMap::new(shape, default_label_table()),
            DEFAULT_LABEL_ID,
        )
    }

    /// Construct an editor with a caller-provided table and active label.
    ///
    /// Returns `Err` when `active_label_id` is background or is absent from the
    /// provided label table. The label map is initialized as background.
    pub fn with_table(
        shape: [usize; 3],
        table: LabelTable,
        active_label_id: impl Into<LabelId>,
    ) -> Result<Self, String> {
        let active_label_id = active_label_id.into();
        validate_label_exists(&table, active_label_id)?;
        Ok(Self::start(LabelMap::new(shape, table), active_label_id))
    }

    /// Preserve supplied metadata and append missing foreground IDs in
    /// ascending order. Start on the smallest nonzero ID in the union of
    /// the table and voxels. If that set is empty, install the default label.
    pub fn from_label_map(mut map: LabelMap) -> Self {
        let present = map.present_labels();
        map.table.fill_missing(present);
        let active = map
            .table
            .entries()
            .iter()
            .map(|e| e.id)
            .filter(|&id| id != LabelId::BACKGROUND)
            .min_by_key(|id| id.0)
            .unwrap_or_else(|| add_default_label(&mut map.table));
        Self::start(map, active)
    }

    fn start(map: LabelMap, active_label_id: LabelId) -> Self {
        Self {
            map,
            history: UndoRedoStack::new(None),
            stroke: None,
            active_label_id,
        }
    }

    /// Current immutable label map snapshot.
    pub fn current_map(&self) -> &LabelMap {
        &self.map
    }

    /// Current active foreground label ID.
    pub fn active_label_id(&self) -> LabelId {
        self.active_label_id
    }

    /// Number of states including the initial map and any changed open stroke.
    pub fn history_depth(&self) -> usize {
        self.history.history_depth() + usize::from(self.has_pending_changes())
    }

    /// Select an existing foreground label as the active paint target.
    pub fn set_active_label(&mut self, label_id: impl Into<LabelId>) -> Result<(), String> {
        let label_id = label_id.into();
        validate_label_exists(&self.current_map().table, label_id)?;
        self.active_label_id = label_id;
        Ok(())
    }

    /// Add a label to the current table and make it active.
    ///
    /// The ID is the smallest positive integer absent from the current table.
    ///
    /// # Errors
    ///
    /// [`AnnotationError::DuplicateLabel`] if the chosen ID is taken, which
    /// `next_free_id` rules out.
    pub fn add_label(
        &mut self,
        name: impl Into<String>,
        color: RgbaBytes,
    ) -> Result<LabelId, AnnotationError> {
        self.add_with(|id| ritk_annotation::LabelEntry::new(id, name, color))
    }

    pub(crate) fn add_palette_label(&mut self) -> Result<LabelId, AnnotationError> {
        self.add_with(ritk_annotation::LabelEntry::placeholder)
    }

    fn add_with(
        &mut self,
        make_entry: impl FnOnce(LabelId) -> ritk_annotation::LabelEntry,
    ) -> Result<LabelId, AnnotationError> {
        let id = self.map.table.next_free_id();
        let entry = make_entry(id);
        self.finish_stroke();
        self.map.table.add_label(id, &entry.name, entry.color)?;
        let previous = std::mem::replace(&mut self.active_label_id, id);
        self.history.push(Some(Edit::Add { entry, previous }));
        Ok(id)
    }

    /// Set label visibility in the current table.
    pub fn set_label_visibility(
        &mut self,
        label_id: impl Into<LabelId>,
        visible: Visibility,
    ) -> Result<(), String> {
        let id = label_id.into();
        let old = self
            .map
            .table
            .get_label(id)
            .ok_or_else(|| format!("label id {id} is not present"))?
            .visible;
        if old != visible {
            self.finish_stroke();
            self.map.table.set_visibility(id, visible);
            self.history
                .push(Some(Edit::Visibility { id, old, visible }));
        }
        Ok(())
    }

    /// Paint one voxel with the active label.
    pub fn paint_voxel(&mut self, idx: [usize; 3]) -> Result<usize, String> {
        self.paint_sphere(idx, 0)
    }

    /// Erase one voxel to background.
    pub fn erase_voxel(&mut self, idx: [usize; 3]) -> Result<usize, String> {
        self.erase_sphere(idx, 0)
    }

    /// Paint a closed integer ball with the active label.
    pub fn paint_sphere(&mut self, center: [usize; 3], radius: usize) -> Result<usize, String> {
        validate_label_exists(&self.current_map().table, self.active_label_id)?;
        self.apply_sphere(center, radius, self.active_label_id)
    }

    /// Erase a closed integer ball to background label `0`.
    pub fn erase_sphere(&mut self, center: [usize; 3], radius: usize) -> Result<usize, String> {
        self.apply_sphere(center, radius, LabelId::BACKGROUND)
    }

    /// Undo a stroke, standalone dab or table edit.
    pub fn undo(&mut self) -> bool {
        self.finish_stroke();
        let Some(edit) = self.history.current() else {
            return false;
        };
        edit.revert(&mut self.map, &mut self.active_label_id);
        self.history.undo()
    }

    /// Restore a previously undone edit.
    pub fn redo(&mut self) -> bool {
        self.finish_stroke();
        if !self.history.redo() {
            return false;
        }
        self.history
            .current()
            .as_ref()
            .expect("only edits enter the redo stack")
            .apply(&mut self.map, &mut self.active_label_id);
        true
    }

    /// Whether undo is currently available.
    pub fn can_undo(&self) -> bool {
        self.has_pending_changes() || self.history.can_undo()
    }

    /// Whether redo is currently available.
    pub fn can_redo(&self) -> bool {
        !self.has_pending_changes() && self.history.can_redo()
    }

    /// Sorted `(label_id, voxel_count)` pairs for labels present in the map.
    pub fn label_counts(&self) -> Vec<(LabelId, usize)> {
        self.current_map()
            .present_labels()
            .into_iter()
            .map(|id| (id, self.current_map().count_label(id)))
            .collect()
    }

    fn apply_sphere(
        &mut self,
        center: [usize; 3],
        radius: usize,
        label_id: LabelId,
    ) -> Result<usize, String> {
        validate_index(self.current_map().shape.0, center)?;

        let shape = self.map.shape.0;
        let [z_min, y_min, x_min] = [
            center[0].saturating_sub(radius),
            center[1].saturating_sub(radius),
            center[2].saturating_sub(radius),
        ];
        let [z_max, y_max, x_max] = [
            center[0].saturating_add(radius).min(shape[0] - 1),
            center[1].saturating_add(radius).min(shape[1] - 1),
            center[2].saturating_add(radius).min(shape[2] - 1),
        ];
        let radius_squared = radius.saturating_mul(radius);
        let mut standalone = Vec::new();
        let changes = self.stroke.as_mut().unwrap_or(&mut standalone);
        let start = changes.len();

        for z in z_min..=z_max {
            let dz = z.abs_diff(center[0]);
            for y in y_min..=y_max {
                let dy = y.abs_diff(center[1]);
                for x in x_min..=x_max {
                    let dx = x.abs_diff(center[2]);
                    let distance_squared = dz
                        .saturating_mul(dz)
                        .saturating_add(dy.saturating_mul(dy))
                        .saturating_add(dx.saturating_mul(dx));
                    if distance_squared <= radius_squared {
                        let idx = [z, y, x];
                        let old = self.map.label_at(idx);
                        if old != label_id {
                            changes.push(VoxelChange {
                                idx,
                                old,
                                new: label_id,
                            });
                            self.map.set_label_at(idx, label_id);
                        }
                    }
                }
            }
        }

        let changed = changes.len() - start;
        if !standalone.is_empty() {
            self.history.push(Some(Edit::Stroke(standalone)));
        }
        Ok(changed)
    }
}

/// Construct a default single-label table suitable for a freshly loaded
/// segmentation with no pre-existing labels.
pub fn default_label_table() -> LabelTable {
    let mut table = LabelTable::new();
    add_default_label(&mut table);
    table
}

fn add_default_label(table: &mut LabelTable) -> LabelId {
    table
        .add_label(DEFAULT_LABEL_ID, DEFAULT_LABEL_NAME, DEFAULT_LABEL_COLOR)
        .expect("a table without foreground labels cannot contain label 1");
    DEFAULT_LABEL_ID
}

fn validate_label_exists(table: &LabelTable, label_id: impl Into<LabelId>) -> Result<(), String> {
    let label_id = label_id.into();
    if label_id == LabelId::BACKGROUND {
        return Err("background label 0 cannot be active".to_string());
    }
    if table.get_label(label_id).is_none() {
        return Err(format!("label id {label_id} is not present"));
    }
    Ok(())
}

fn validate_index(shape: [usize; 3], [z, y, x]: [usize; 3]) -> Result<(), String> {
    if shape.contains(&0) {
        return Err(format!("label map shape {:?} has an empty axis", shape));
    }
    if z >= shape[0] || y >= shape[1] || x >= shape[2] {
        return Err(format!(
            "label index [{z},{y},{x}] out of bounds for shape {:?}",
            shape
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
