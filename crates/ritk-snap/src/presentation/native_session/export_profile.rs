//! Scope and metadata profile shared by desktop and browser exports.
use ritk_io::format::dicom::anonymize::{
    AnonymizationProfile, CodedExportError, CodedStudyProfile,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AnonymizationScope {
    Study,
    Series,
}

/// Which RITK anonymization profile a de-identified export applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::presentation::native_session) enum Deidentification {
    /// [`AnonymizationProfile::BasicReplaceUids`]: study, series, acquisition
    /// and content dates and times and the study and series descriptions stay.
    Basic,
    /// [`AnonymizationProfile::Enhanced`]: those dates and times are emptied
    /// and the study and series descriptions are removed.
    Strict,
    Coded(CodedStudyProfile),
}

pub(super) enum ExportPolicy {
    General(AnonymizationProfile),
    Coded(CodedStudyProfile),
}

impl Deidentification {
    pub(super) const fn profile(self) -> ExportPolicy {
        match self {
            Self::Basic => ExportPolicy::General(AnonymizationProfile::BasicReplaceUids),
            Self::Strict => ExportPolicy::General(AnonymizationProfile::Enhanced),
            Self::Coded(code) => ExportPolicy::Coded(code.for_local_review()),
        }
    }

    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::Basic => "Basic",
            Self::Strict => "Strict",
            Self::Coded(_) => "Coded",
        }
    }
}

impl super::NativeViewerSession {
    pub(super) fn start_study_review(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        if self.mask_job.is_some() {
            self.active_app_mut().status_message = "Masking in progress. Esc cancels.".into();
            return;
        }
        self.end_held_gestures();
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.exported_copy = None;
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.web_export = None;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if self.import.is_some()
            || self
                .series_browser
                .as_ref()
                .is_some_and(|browser| browser.incomplete || browser.pending.is_some())
        {
            self.window_chrome.subject_report(
                None,
                "Finish loading the complete study or reopen the source.".into(),
                None,
            );
            return;
        }
        let index = if self.workspace_layout.is_grid() && self.active_panel > 0 {
            self.compare_panels
                .get(self.active_panel - 1)
                .and_then(|p| p.series_index)
        } else {
            self.primary_series_index
        };
        let choice = index.and_then(|i| self.series_browser.as_ref()?.choice(i));
        if let Some(choice) = choice
            && let Some(uid) = choice.study_uid.clone()
        {
            let label = match choice.modality.as_ref() {
                "CT" => "CT",
                "MR" => "MRI",
                _ => {
                    self.window_chrome.subject_report(
                        None,
                        "Select a classic CT or MRI study.".into(),
                        None,
                    );
                    return;
                }
            };
            if self.series_browser.as_ref().is_some_and(|browser| {
                browser
                    .study_choices(&uid)
                    .any(|item| item.modality != choice.modality)
            }) {
                self.window_chrome.subject_report(
                    None,
                    "Select one study containing only CT or only MRI.".into(),
                    None,
                );
                return;
            }
            self.window_chrome
                .start_subject(uid, choice.study_series_count, label);
        } else {
            self.window_chrome.subject_report(
                None,
                "Open a CT or MRI study and select a populated pane first.".into(),
                None,
            );
        }
    }

    pub(super) fn run_anonymization(
        &mut self,
        scope: AnonymizationScope,
        level: Deidentification,
    ) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        let result = self.anonymize_from_dialog(scope, level);
        #[cfg(target_arch = "wasm32")]
        let result = {
            self.end_held_gestures();
            self.prepare_web_export(scope, level).map(|()| true)
        };
        match result {
            Ok(changed) => changed,
            Err(error) => {
                if matches!(level, Deidentification::Coded(_)) {
                    let safe = error
                        .downcast_ref::<CodedExportError>()
                        .copied()
                        .unwrap_or(CodedExportError::Files);
                    self.window_chrome
                        .subject_report(None, safe.to_string(), None);
                    self.active_app_mut().status_message =
                        "Study export failed. Do not import.".into();
                } else {
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        self.active_app_mut().status_message =
                            super::deidentify::failure_status(&error);
                    }
                    #[cfg(target_arch = "wasm32")]
                    {
                        self.active_app_mut().status_message =
                            "Could not export the selected DICOM data. No copy was prepared."
                                .into();
                    }
                }
                true
            }
        }
    }
}

/// Compression and clock provenance must survive both masked and direct export.
#[derive(Clone, Copy)]
pub(super) struct StudySummary {
    pub(super) clock: ritk_io::format::dicom::anonymize::StudyClock,
    pub(super) converted: usize,
    pub(super) review_only: usize,
}

impl StudySummary {
    pub(super) fn from_report<T>(
        report: &ritk_io::format::dicom::anonymize::CodedStudyReport<T>,
    ) -> Self {
        Self {
            clock: report.export.clock,
            converted: report.converted,
            review_only: report.review_only,
        }
    }

    pub(super) fn warning(self) -> Option<&'static str> {
        if self.review_only > 0 {
            Some("Review only. Prior loss or uncertain compression. Do not use for treatment planning.")
        } else {
            clock_warning(self.clock)
        }
    }
}

/// Keep the report within the existing single-line dialog, including when
/// the study clock or optional masking report needs the remaining lines.
pub(super) fn export_detail(
    images: usize,
    omitted: usize,
    converted: usize,
    action: &str,
) -> String {
    if converted == 0 {
        format!("{images} images {action}. {omitted} presentations omitted.")
    } else {
        format!("{images} images. {converted} converted to uncompressed. {omitted} omitted.")
    }
}

pub(super) fn clock_warning(
    clock: ritk_io::format::dicom::anonymize::StudyClock,
) -> Option<&'static str> {
    match (clock.date_filled, clock.time_filled) {
        (true, true) => Some("Study date and time filled with 1900-01-01 at 00:00."),
        (true, false) => Some("Study date filled with 1900-01-01. Original date unknown."),
        (false, true) => Some("Study time filled with 00:00. Original time unknown."),
        (false, false) if clock.previously_changed => {
            Some("Source dates or times were previously changed or removed.")
        }
        (false, false) => None,
    }
}

pub(super) fn masked_status(
    level: Deidentification,
    report: ritk_io::format::dicom::anonymize::TextMaskReport,
) -> String {
    format!(
        "Review pixels | {} regions masked in {} frames ({})",
        report.regions,
        report.frames,
        level.label()
    )
}
impl super::NativeViewerSession {
    pub(super) fn toggle_mask_review(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        if self.mask_job.is_some() {
            return;
        }
        if !self.window_chrome.mask_burned_text {
            self.toggle_burned_text();
        }
        self.window_chrome.review_masks = !self.window_chrome.review_masks;
        self.active_app_mut().status_message = if self.window_chrome.review_masks {
            "Local OCR on. Review every frame before export."
        } else {
            "Local OCR on. Check exported pixels for missed text."
        }
        .into();
    }
    pub(super) fn toggle_burned_text(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        if self.mask_job.is_some() {
            self.active_app_mut().status_message = "Masking in progress. Esc cancels.".into();
            return;
        }
        self.window_chrome.mask_burned_text = !self.window_chrome.mask_burned_text;
        self.window_chrome.review_masks = false;
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.exported_copy = None;
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.web_export = None;
        }
        self.active_app_mut().status_message = if self.window_chrome.mask_burned_text {
            "Masking on. Local OCR. Review for missed text and obscured anatomy."
        } else {
            "Masking off. Burned-in text stays in copies."
        }
        .into();
    }
}
