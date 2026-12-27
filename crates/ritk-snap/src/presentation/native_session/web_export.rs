//! Browser delivery of verified DICOM copies. Only neutral Part 10 instances enter the ZIP.
use super::{
    export_profile::{AnonymizationScope, Deidentification, ExportPolicy},
    NativeViewerSession, SeriesBrowser,
};
use anyhow::{Context, Result};
use ritk_io::format::dicom::anonymize::{
    anonymize_dicom_buffers, anonymize_dicom_buffers_with_editor, AnonymizeOptions,
};
use std::io::{Cursor, Write};
use zip::{write::SimpleFileOptions, ZipWriter};

pub(super) struct WebExport {
    files: Vec<(String, Vec<u8>)>,
    pub(super) download: Option<Vec<u8>>,
    pub(super) filename: String,
}

use super::mask_preview::Preview;
use crate::dicom::identifiers::IdentifierMasks;
use ritk_io::format::dicom::anonymize::{MaskFrame, MaskRect, TextMaskEditor};
use sha2::{Digest, Sha256};
use std::{collections::VecDeque, ops::ControlFlow};

pub(super) struct Review {
    scope: AnonymizationScope,
    level: Deidentification,
    fingerprint: [u8; 32],
    pending: VecDeque<Preview>,
    accepted: VecDeque<Vec<MaskRect>>,
}

enum Editor {
    Automatic,
    Collect(Review),
    Apply(VecDeque<Vec<MaskRect>>),
}

impl TextMaskEditor for Editor {
    fn select(
        &mut self,
        frame: MaskFrame<'_>,
        proposals: Vec<MaskRect>,
    ) -> Result<ControlFlow<(), Vec<MaskRect>>> {
        if let Self::Apply(approved) = self {
            return Ok(ControlFlow::Continue(
                approved.pop_front().context("unreviewed frame")?,
            ));
        }
        let selected = IdentifierMasks.select(frame, proposals)?;
        if let Self::Collect(review) = self
            && let ControlFlow::Continue(regions) = &selected
        {
            review
                .pending
                .push_back(Preview::new(frame, regions.clone()));
        }
        Ok(selected)
    }
}

impl NativeViewerSession {
    pub(super) fn finish_mask_review(&mut self, approve: bool) {
        let (Some(preview), Some(mut review)) =
            (self.window_chrome.preview.take(), self.web_review.take())
        else {
            return;
        };
        if !approve {
            self.active_app_mut().status_message =
                "Mask review cancelled. No download prepared.".into();
            return;
        }
        review.accepted.push_back(preview.regions);
        let (scope, level) = (review.scope, review.level);
        let next = review.pending.pop_front();
        self.web_review = Some(review);
        if let Some(next) = next {
            self.show_mask_review(next);
        } else {
            self.run_anonymization(scope, level);
        }
    }

    pub(super) fn prepare_web_export(
        &mut self,
        scope: AnonymizationScope,
        level: Deidentification,
    ) -> Result<()> {
        self.web_export = None;
        let reviewed = self.web_review.take();
        let browser = self.series_browser.as_ref().context("no DICOM study")?;
        let index = if self.workspace_layout.is_grid() && self.active_panel > 0 {
            self.compare_panels
                .get(self.active_panel - 1)
                .and_then(|pane| pane.series_index)
        } else {
            self.primary_series_index
        }
        .context("no active series")?;
        let choice = browser.choice(index).context("missing selected series")?;
        let mut files = Vec::new();
        match scope {
            AnonymizationScope::Series => {
                files.extend(browser.export_files(choice)?.collect::<Result<Vec<_>>>()?)
            }
            AnonymizationScope::Study => {
                let uid = choice.study_uid.as_deref().context("missing study UID")?;
                for series in browser.study_choices(uid) {
                    files.extend(browser.export_files(series)?.collect::<Result<Vec<_>>>()?);
                }
            }
        }
        let selected = files.len();
        let mask = self.window_chrome.mask_burned_text;
        // Bind approval to ordered source bytes, scope and profile. No
        // download exists until every frame is approved and verified again.
        let mut editor = if mask && self.window_chrome.review_masks {
            let mut digest = Sha256::new();
            for (_, bytes) in &files {
                digest.update(bytes.len().to_le_bytes());
                digest.update(bytes);
            }
            let fingerprint = digest.finalize().into();
            if let Some(review) = reviewed {
                anyhow::ensure!(
                    review.pending.is_empty()
                        && review.fingerprint == fingerprint
                        && review.scope == scope
                        && review.level == level,
                    "selection changed during review"
                );
                Editor::Apply(review.accepted)
            } else {
                Editor::Collect(Review {
                    scope,
                    level,
                    fingerprint,
                    pending: VecDeque::new(),
                    accepted: VecDeque::new(),
                })
            }
        } else {
            anyhow::ensure!(reviewed.is_none(), "review settings changed");
            Editor::Automatic
        };
        let (files, coded, counts) = match level.profile() {
            ExportPolicy::General(profile) => {
                let options = AnonymizeOptions::with_fresh_salt(profile)?;
                if mask {
                    let (copies, counts) =
                        anonymize_dicom_buffers_with_editor(files, &options, &mut editor)?;
                    (copies, None, Some(counts))
                } else {
                    (anonymize_dicom_buffers(files, &options)?, None, None)
                }
            }
            ExportPolicy::Coded(profile) => {
                let (coded, counts) = if mask {
                    let (coded, counts) =
                        profile.export_buffers_report_with_editor(files, &mut editor)?;
                    (coded, Some(counts))
                } else {
                    (profile.export_buffers_report(files)?, None)
                };
                let summary = super::export_profile::StudySummary::from_report(&coded);
                (coded.export.output, Some(summary), counts)
            }
        };
        match editor {
            Editor::Collect(mut review) => {
                let first = review.pending.pop_front().context("no frames for review")?;
                self.web_review = Some(review);
                self.show_mask_review(first);
                return Ok(());
            }
            Editor::Apply(remaining) => {
                anyhow::ensure!(remaining.is_empty(), "reviewed frame count changed")
            }
            Editor::Automatic => {}
        }
        let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
        let options =
            SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
        for (name, payload) in &files {
            zip.start_file(name, options)?;
            zip.write_all(payload)?;
        }
        let download = Some(zip.finish()?.into_inner());
        let summary = counts.map(|counts| super::export_profile::masked_status(level, counts));
        let warning = coded.and_then(|s| s.warning());
        if let Some(study) = coded {
            let detail = super::export_profile::export_detail(
                files.len(),
                selected - files.len(),
                study.converted,
                "prepared",
            );
            self.window_chrome
                .subject_report(Some(study), detail, counts);
        }
        let mut filename = format!("AsterSlice-{}", level.label());
        if coded.is_some_and(|study| study.review_only > 0) {
            filename.push_str("-Review-Only");
        }
        if mask {
            filename.push_str("-Masked-Review");
        }
        if coded.is_some_and(|s| super::export_profile::clock_warning(s.clock).is_some()) {
            filename.push_str("-Check-Clock");
        }
        filename.push_str(".zip");
        self.active_app_mut().status_message =
            warning.map(str::to_owned).or(summary).unwrap_or_else(|| {
                format!(
                    "{} copy prepared for download ({} DICOM instances). Burned-in text remains.",
                    level.label(),
                    files.len()
                )
            });
        self.web_export = Some(WebExport {
            files,
            download,
            filename,
        });
        Ok(())
    }

    pub(super) fn reopen_web_export(&mut self) -> Result<()> {
        let export = self.web_export.as_ref().context("no completed export")?;
        let files: Vec<_> = export
            .files
            .iter()
            .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
            .collect();
        self.open_catalog(SeriesBrowser::from_scans(
            ritk_io::scan_dicom_part10_catalog(&files)?,
        )?)
    }
}
