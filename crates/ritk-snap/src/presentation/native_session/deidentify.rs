//! Export a de-identified copy of the study or series in the active pane.
//!
//! The viewer never rewrites the study it displays: the copy goes to a folder
//! the reader picks, and RITK refuses a folder that overlaps the source or
//! already holds files. Text masking is opt-in and applies to the copy alone.
mod masking;
pub(super) use masking::MaskJob;

use super::dialog::pick_folder;
use super::series_browser::{SeriesBrowser, SeriesChoice};
use super::NativeViewerSession;
use crate::dicom::input_path::classify_dicom_input_path;
use anyhow::{anyhow, Context, Result};
use ritk_io::format::dicom::anonymize::{
    anonymize_dicom_selection, verify::VerifyIssue, AnonymizeOptions, StudyAnonymizeError,
};
use std::path::{Path, PathBuf};

use super::export_profile::{AnonymizationScope, Deidentification, ExportPolicy};

/// Access every verification issue even when cleanup adds a second error.
fn verification_issues(error: &StudyAnonymizeError) -> &[(PathBuf, VerifyIssue)] {
    match error {
        StudyAnonymizeError::Verification(issues) => issues,
        StudyAnonymizeError::Retained { cause, .. } => verification_issues(cause),
        _ => &[],
    }
}

/// Report structural diagnostics unless any issue identifies the source patient.
/// The path attached to a structural issue can contain the same identifying text.
pub(super) fn failure_status(error: &anyhow::Error) -> String {
    let issues = error
        .downcast_ref::<StudyAnonymizeError>()
        .map(verification_issues)
        .unwrap_or_default();
    if issues.iter().any(|(_, issue)| {
        matches!(
            issue,
            VerifyIssue::PatientLeak { .. } | VerifyIssue::ResidualIdentifier { .. }
        )
    }) {
        return format!(
            "De-identified export failed: {error}; identifying metadata remains in the copy."
        );
    }
    match issues.first() {
        Some((path, issue)) => format!(
            "De-identified export failed: {error:#}; first: {issue} in {}",
            path.display()
        ),
        None => format!("De-identified export failed: {error:#}"),
    }
}

fn selected_paths<'a>(choices: impl IntoIterator<Item = &'a SeriesChoice>) -> Vec<&'a Path> {
    choices
        .into_iter()
        .flat_map(|choice| choice.acquisition.file_paths.iter().map(PathBuf::as_path))
        .collect()
}

impl NativeViewerSession {
    /// Ask for an output folder and export the active DICOM selection into it.
    ///
    /// Returns whether the session changed; a cancelled dialog changes nothing.
    pub(super) fn anonymize_from_dialog(
        &mut self,
        scope: AnonymizationScope,
        level: Deidentification,
    ) -> Result<bool> {
        if self.mask_job.is_some() {
            self.active_app_mut().status_message = "Masking in progress. Esc cancels.".into();
            return Ok(true);
        }
        self.end_held_gestures();
        if self.anonymization_selection().is_none() {
            self.active_app_mut().status_message =
                "Open a DICOM study from disk and select a series or a populated pane.".to_owned();
            return Ok(true);
        }
        let selected = pick_folder().context("show native de-identified export picker")?;
        let Some(output) = selected else {
            return Ok(false);
        };
        self.anonymize_to(&output, scope, level)?;
        Ok(true)
    }

    /// Export the cataloged instances of the active DICOM selection.
    pub(super) fn anonymize_to(
        &mut self,
        output: &Path,
        scope: AnonymizationScope,
        level: Deidentification,
    ) -> Result<()> {
        anyhow::ensure!(self.mask_job.is_none(), "Text masking in progress.");
        self.exported_copy = None;
        let (path, browser, choice) = self
            .anonymization_selection()
            .context("no cataloged DICOM series is active")?;
        let input = classify_dicom_input_path(path);
        let source = match input.dicom_root() {
            Some(root) if root.as_os_str().is_empty() => Path::new("."),
            Some(root) => root,
            None => return Err(anyhow!("no DICOM source is open")),
        };
        let (label, instances) = match scope {
            AnonymizationScope::Study => {
                anyhow::ensure!(
                    !browser.incomplete,
                    "Incomplete import. Reopen the complete folder before exporting a study."
                );
                let uid = choice
                    .study_uid
                    .as_deref()
                    .context("active series has no DICOM study UID")?;
                ("Active study", selected_paths(browser.study_choices(uid)))
            }
            AnonymizationScope::Series => ("Active series", selected_paths([choice])),
        };
        if self.window_chrome.mask_burned_text {
            self.mask_job = Some(MaskJob::start(
                source.to_owned(),
                instances.into_iter().map(Path::to_owned).collect(),
                output,
                level,
                self.window_chrome.review_masks,
            ));
            self.active_app_mut().status_message =
                "Scanning for burned-in text... Esc cancels.".into();
            return Ok(());
        }
        let (report, coded) = match level.profile() {
            ExportPolicy::General(profile) => {
                let options = AnonymizeOptions::with_fresh_salt(profile)
                    .context("draw a UID salt from the operating system")?;
                (
                    anonymize_dicom_selection(source, &instances, output, &options)?,
                    None,
                )
            }
            ExportPolicy::Coded(profile) => {
                let coded = profile.export_selection_report(source, &instances, output)?;
                (
                    coded.export.output,
                    Some((coded.export.clock, coded.converted)),
                )
            }
        };
        self.exported_copy = Some(output.to_owned());
        if let Some((clock, converted)) = coded {
            self.window_chrome.subject_report(
                Some(clock),
                super::export_profile::export_detail(
                    report.instances_written,
                    report.presentations_omitted,
                    converted,
                    "exported",
                ),
                None,
            );
            self.active_app_mut().status_message = super::export_profile::clock_warning(clock)
                .unwrap_or("Study copy written. Review pixels before transfer.")
                .into();
            return Ok(());
        }
        self.active_app_mut().status_message = format!(
            "{label} ({}): {} DICOM instance(s) exported. {} presentations omitted. Review pixels for embedded text. Destination {}",
            level.label(),
            report.instances_written,
            report.presentations_omitted,
            output.display(),
        );
        Ok(())
    }

    fn anonymization_selection(&self) -> Option<(&Path, &SeriesBrowser, &SeriesChoice)> {
        let path = self.study_root.as_deref()?;
        let browser = self.series_browser.as_ref()?;
        let index = if self.workspace_layout.is_grid() && self.active_panel > 0 {
            self.compare_panels.get(self.active_panel - 1)?.series_index
        } else {
            self.primary_series_index
        }?;
        Some((path, browser, browser.choice(index)?))
    }
}
