//! Workstation label commands operate only on the focused acquisition.

use crate::app::SnapApp;
use crate::label::LabelEditor;
use ritk_annotation::{LabelId, Visibility};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LabelAction {
    #[cfg(not(target_arch = "wasm32"))]
    Nifti,
    #[cfg(not(target_arch = "wasm32"))]
    Seg,
    Radius(crate::label::brush::BrushRadius),
    Add,
    Next,
    Select(LabelId),
    SetVisibility(LabelId, Visibility),
    Visibility,
    Undo,
    Redo,
}

impl LabelAction {
    pub(super) fn apply(self, app: &mut SnapApp) -> bool {
        if app.pointer.owner.is_some() {
            app.status_message = "Finish the current gesture before changing labels.".into();
            return false;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if matches!(self, Self::Nifti | Self::Seg) {
            return self.import(app);
        }
        if let Self::Radius(radius) = self {
            if app.label_brush(radius).is_none() {
                app.status_message = crate::label::brush::SPACING_REQUIRED.into();
            } else {
                app.label_brush_radius = radius;
                app.status_message = "Brush radius updated.".into();
            }
            return true;
        }
        let editor = match self {
            Self::Add => app.ensure_label_editor(),
            _ => app.label_editor.as_mut(),
        };
        let Some(editor) = editor else {
            app.status_message = "Paint or import labels first.".into();
            return true;
        };
        match self.edit(editor) {
            Ok(()) => {
                let (subject, id) = match self {
                    Self::SetVisibility(id, _) => ("Label", id),
                    _ => ("Active label", editor.active_label_id()),
                };
                let visible = editor
                    .current_map()
                    .table
                    .get_label(id)
                    .map(|entry| entry.visible);
                app.status_message = match visible {
                    Some(Visibility::Visible) => format!("{subject} {id} is visible."),
                    Some(Visibility::Hidden) => format!("{subject} {id} is hidden."),
                    None => format!("Missing active label {id}."),
                };
                app.bump_visual_revision();
            }
            Err(reason) => app.status_message = reason,
        }
        true
    }

    fn edit(self, editor: &mut LabelEditor) -> Result<(), String> {
        let active = editor.active_label_id();
        let table = &editor.current_map().table;
        match self {
            Self::Radius(_) => unreachable!("radius precedes editor access"),
            Self::Add => editor
                .add_palette_label()
                .map(|_| ())
                .map_err(|e| e.to_string()),
            Self::Next => {
                // The lexicographic minimum is the smallest ID above the
                // current one, wrapping to the first foreground ID.
                let next = table
                    .entries()
                    .iter()
                    .map(|e| e.id)
                    .filter(|id| *id != LabelId::BACKGROUND)
                    .min_by_key(|id| (id.0 <= active.0, id.0))
                    .ok_or("No foreground labels.")?;
                editor.set_active_label(next)
            }
            Self::Select(id) => editor.set_active_label(id),
            Self::SetVisibility(id, visible) => editor.set_label_visibility(id, visible),
            Self::Visibility => {
                let entry = table.get_label(active).ok_or("Missing active label.")?;
                let visible = match entry.visible {
                    Visibility::Hidden => Visibility::Visible,
                    Visibility::Visible => Visibility::Hidden,
                };
                editor.set_label_visibility(active, visible)
            }
            Self::Undo => editor
                .undo()
                .then_some(())
                .ok_or_else(|| "No label edit to undo.".into()),
            Self::Redo => editor
                .redo()
                .then_some(())
                .ok_or_else(|| "No label edit to redo.".into()),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Nifti | Self::Seg => unreachable!("file commands precede editor access"),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn import(self, app: &mut SnapApp) -> bool {
        // A redo branch also contains edits. Never discard either direction
        // of history as a side effect of choosing another mask.
        if app
            .label_editor
            .as_ref()
            .is_some_and(|e| e.can_undo() || e.can_redo())
        {
            app.status_message =
                "Label edits retained. Open a fresh panel to import labels.".into();
            return true;
        }
        match super::dialog::pick_file() {
            Ok(Some(path)) if self == Self::Nifti => app.load_segmentation_nifti_file(&path),
            Ok(Some(path)) => app.load_segmentation_dicom_seg_file(&path),
            Ok(None) => return false,
            Err(error) => app.status_message = format!("Label file selection failed: {error}"),
        }
        true
    }
}
