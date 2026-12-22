//! Write a repaired copy of the open study from the native shell.
//!
//! The copy goes to a folder the reader picks; the displayed study is not
//! rewritten, and RITK refuses a folder that overlaps the source or already
//! holds files.

use super::dialog::pick_folder;
use super::NativeViewerSession;
use anyhow::{anyhow, Context, Result};
use ritk_io::format::dicom::repair::{
    repair_dicom_study_with_input, StudyRepairInput, StudyRepairReport,
};
use std::path::Path;

pub(super) fn repair_status(report: StudyRepairReport) -> String {
    let left_out = report.non_dicom_skipped + report.indexes_omitted;
    let omitted = if left_out == 0 {
        String::new()
    } else {
        format!(" {left_out} file(s) left out (not DICOM, or a DICOMDIR).")
    };
    let recovered = if report.native_headers_recovered == 0 {
        String::new()
    } else {
        format!(
            " Reconstructed Part 10 metadata for {} native instance(s).",
            report.native_headers_recovered
        )
    };
    let framing = if report.preambles_restored == 0 && report.retired_group_lengths_removed == 0 {
        String::new()
    } else {
        format!(
            " Restored {} preamble(s); removed {} retired group length(s).",
            report.preambles_restored, report.retired_group_lengths_removed
        )
    };
    let protected = if report.signed_instances_preserved == 0 {
        String::new()
    } else {
        format!(
            " Preserved {} signature-bearing instance(s) byte-for-byte, including {} without Part 10 framing; signatures not verified.",
            report.signed_instances_preserved, report.signed_native_instances_preserved
        )
    };
    let unresolved = if report.unresolved.has_unresolved() {
        format!(
            " Review {} instance(s): {} date(s), {} time(s), {} UID(s), and {} nontext element(s) retained without repair.",
            report.instances_with_unresolved_values,
            report.unresolved.dates,
            report.unresolved.times,
            report.unresolved.uids,
            report.unresolved.nontext_elements,
        )
    } else {
        String::new()
    };
    format!(
        "Wrote {} instance(s). {} changed: {} date(s), {} time(s) and {} UID(s) rewritten, \
         file meta UIDs aligned in {} instance(s).{recovered}{framing}{omitted}{protected}{unresolved}",
        report.instances_written,
        report.instances_repaired,
        report.values.dates,
        report.values.times,
        report.values.uids,
        report.file_meta_uids_aligned,
    )
}

pub(super) fn repair_failure(error: &anyhow::Error) -> String {
    use ritk_io::format::dicom::repair::StudyRepairError;
    error.downcast_ref::<StudyRepairError>().map_or_else(
        || "Could not select the DICOM repair folders".to_owned(),
        StudyRepairError::diagnostic,
    )
}

impl NativeViewerSession {
    /// Ask for a source folder if no study is open, then an output folder.
    ///
    /// A bare-only study can thus be repaired even before ordinary loading
    /// succeeds. A cancelled dialog does not write files or replace the study.
    pub(super) fn repair_study_from_dialog(&mut self) -> Result<bool> {
        self.repair_study_with_picker(|description| pick_folder().context(description))
    }

    pub(super) fn repair_study_with_picker(
        &mut self,
        mut pick_folder: impl FnMut(&'static str) -> Result<Option<std::path::PathBuf>>,
    ) -> Result<bool> {
        self.end_held_gestures();
        let selected_source = if self.study_root.is_none() {
            let Some(source) = pick_folder("select source study to repair")? else {
                return Ok(false);
            };
            Some(source)
        } else {
            None
        };
        let Some(output) = pick_folder("show native repaired copy picker")? else {
            return Ok(false);
        };
        if let Some(source) = selected_source {
            self.repair_source_to(Some(&source), &output)?;
        } else {
            self.repair_study_to(&output)?;
        }
        Ok(true)
    }

    /// Write a repaired copy of the open study into `output`.
    pub(super) fn repair_study_to(&mut self, output: &Path) -> Result<()> {
        self.repair_source_to(None, output)
    }

    fn repair_source_to(&mut self, selected: Option<&Path>, output: &Path) -> Result<()> {
        let source = selected
            .or(self.study_root.as_deref())
            .ok_or_else(|| anyhow!("no study folder is open"))?;
        let report = repair_dicom_study_with_input(
            source,
            output,
            StudyRepairInput::RecoverNative,
            |_, _| {},
        )?;
        self.active_app_mut().status_message = repair_status(report);
        Ok(())
    }
}

impl NativeViewerSession {
    pub(super) fn export_corrected_from_dialog(&mut self) -> bool {
        self.end_held_gestures();
        let result = (|| -> Result<_> {
            let volume = self
                .active_app()
                .loaded
                .as_ref()
                .context("Open a DICOM series first")?;
            let Some(parent) = pick_folder()? else {
                return Ok(None);
            };
            volume.export_corrected_series(&parent).map(Some)
        })();
        self.active_app_mut().status_message = match result {
            Ok(None) => return false,
            Ok(Some(output)) => format!(
                "Derived series saved in {}. Patient identifiers retained.",
                output.display()
            ),
            Err(error) => format!("Corrected export failed. {error:#}"),
        };
        true
    }
}
