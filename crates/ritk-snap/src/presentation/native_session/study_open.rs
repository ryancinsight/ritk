//! Open Study starts discovery on a worker and installs the catalog later.

use super::series_browser::SeriesBrowser;
use super::session::NativeViewerSession;
use crate::dicom::study_open::{start_study_catalog, StudyOpenStatus};
use anyhow::{anyhow, Context, Result};
use metis_platform::native::{pick, DialogSelection};

impl NativeViewerSession {
    /// Ask for a folder and scan it without blocking the frames after the dialog.
    pub(super) fn begin_study_open(&mut self) -> Result<bool> {
        self.end_held_gestures();
        self.cancel_study_open();
        let selected = pick(DialogSelection::Folder).context("show native study picker")?;
        let Some(path) = selected else {
            return Ok(false);
        };
        let job = start_study_catalog(path);
        *self
            .observation
            .study_open
            .lock()
            .map_err(|_| anyhow!("study open lock was poisoned"))? = Some(job);
        self.app.status_message = "Opening study\u{2026}".to_owned();
        Ok(true)
    }

    /// Drop a scan that has not been installed.
    pub(super) fn cancel_study_open(&mut self) {
        let Ok(mut slot) = self.observation.study_open.lock() else {
            return;
        };
        if let Some(job) = slot.as_ref() {
            job.cancel();
            self.app.status_message = "Study opening cancelled.".to_owned();
        }
        *slot = None;
    }

    /// Install a finished catalog and decode its first series on the load workers.
    pub(super) fn publish_study_open(&mut self) {
        let update = {
            let Ok(mut slot) = self.observation.study_open.lock() else {
                return;
            };
            let Some(job) = slot.as_mut() else {
                return;
            };
            match job.poll() {
                StudyOpenStatus::Running => return,
                update => {
                    *slot = None;
                    update
                }
            }
        };
        match update {
            StudyOpenStatus::Ready(tree) if tree.total_series() == 0 => {
                self.app.status_message = "No DICOM series were found.".to_owned();
            }
            StudyOpenStatus::Ready(tree) => match SeriesBrowser::from_tree(&tree, None) {
                Ok(browser) => {
                    self.series_browser = Some(browser);
                    if let Err(error) = self.open_selected_series(&[0]) {
                        self.app.status_message = format!("Could not open study: {error:#}");
                    }
                }
                Err(error) => {
                    self.app.status_message = format!("Could not open study: {error:#}");
                }
            },
            StudyOpenStatus::Failed(message) => {
                self.app.status_message = format!("Could not open study: {message}");
            }
            StudyOpenStatus::Cancelled | StudyOpenStatus::Running => {}
        }
    }
}
