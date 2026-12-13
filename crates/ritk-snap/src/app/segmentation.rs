//! Admit native label files against the loaded lattice before replacing edits.
//!
//! The dialogs select paths. Both imports validate the exact decoded object
//! used for painting. Failure changes only the status text, so a rejected
//! load preserves labels, undo/redo, the active label and the current study.

// Interactive SEG selection still requires frame of reference identity.
#[cfg(test)]
mod dicom;
mod grid;
mod nifti;

use super::state::SnapApp;
use crate::{label::LabelEditor, LoadedVolume};
use ritk_annotation::LabelMap;
use std::path::Path;

impl SnapApp {
    pub(crate) fn load_segmentation_nifti_file(&mut self, path: &Path) {
        self.import_labels(path, "segmentation", nifti::read);
    }

    #[cfg(test)]
    pub(crate) fn load_segmentation_dicom_seg_file(&mut self, path: &Path) {
        self.import_labels(path, "DICOM-SEG", dicom::read);
    }

    fn import_labels(
        &mut self,
        path: &Path,
        kind: &str,
        read: impl FnOnce(&Path, &LoadedVolume) -> anyhow::Result<LabelMap>,
    ) {
        let Some(volume) = self.loaded.as_ref() else {
            self.status_message = format!("Load {kind}: no volume loaded.");
            return;
        };
        match read(path, volume) {
            Ok(map) => {
                let editor = LabelEditor::from_label_map(map);
                let active = editor.active_label_id();
                self.label_editor = Some(editor);
                self.bump_visual_revision();
                self.status_message = format!("Loaded {kind}. Active label {active}.");
                tracing::info!(kind, "loaded segmentation on the study grid");
            }
            Err(error) => {
                self.status_message = format!("{kind} load failed: {error}");
                tracing::error!(kind, %error, "rejected segmentation");
            }
        }
    }
}
