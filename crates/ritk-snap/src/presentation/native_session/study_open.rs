//! Open Study publishes the catalog and first readable volume together.

use super::series_browser::SeriesBrowser;
use super::session::NativeViewerSession;
use crate::dicom::study_open::{start_prepared_study, PreparedStudy, StudyOpen, StudyOpenStatus};
use anyhow::{anyhow, Context, Result};
use metis_platform::native::{pick, DialogSelection};
use std::path::PathBuf;

impl NativeViewerSession {
    /// Ask for a folder and scan it without blocking the frames after the dialog.
    pub(super) fn begin_study_open(&mut self) -> Result<bool> {
        self.end_held_gestures();
        let selected = pick(DialogSelection::Folder).context("show native study picker")?;
        let Some(path) = selected else {
            return Ok(false);
        };
        self.begin_study_open_path(path)?;
        Ok(true)
    }

    pub(super) fn begin_study_open_path(&mut self, path: PathBuf) -> Result<()> {
        self.cancel_study_open();
        let job = start_prepared_study(path);
        *self
            .observation
            .study_open
            .lock()
            .map_err(|_| anyhow!("study open lock was poisoned"))? = Some(job);
        self.app.status_message = "Opening study\u{2026}".to_owned();
        Ok(())
    }

    /// Drop a scan that has not been installed.
    pub(super) fn cancel_study_open(&mut self) -> bool {
        let Ok(mut slot) = self.observation.study_open.lock() else {
            return false;
        };
        let Some(job) = slot.take() else {
            return false;
        };
        job.cancel();
        self.app.status_message = "Study opening cancelled.".to_owned();
        true
    }

    /// Install a catalog and its first readable volume together.
    pub(super) fn publish_study_open(&mut self) {
        self.publish_study_open_with(StudyOpen::poll);
    }

    #[cfg(test)]
    pub(super) fn wait_for_study_open(&mut self) {
        self.publish_study_open_with(StudyOpen::wait);
    }

    fn publish_study_open_with(
        &mut self,
        poll: impl FnOnce(&mut StudyOpen<PreparedStudy>) -> StudyOpenStatus<PreparedStudy>,
    ) {
        let update = {
            let Ok(mut slot) = self.observation.study_open.lock() else {
                return;
            };
            let Some(job) = slot.as_mut() else {
                return;
            };
            match poll(job) {
                StudyOpenStatus::Running => return,
                update => {
                    *slot = None;
                    update
                }
            }
        };
        self.install_study_open(update);
    }

    fn install_study_open(&mut self, update: StudyOpenStatus<PreparedStudy>) {
        match update {
            StudyOpenStatus::Ready(study) => match prepare_browser(&study) {
                Ok((browser, status)) => {
                    self.install_loaded_catalog(browser, study.volume, status);
                    self.study_root = Some(study.path);
                    self.exported_copy = None;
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

fn prepare_browser(study: &PreparedStudy) -> Result<(SeriesBrowser, String)> {
    let mut browser = SeriesBrowser::from_tree(&study.catalog, None)?;
    let status = browser.select_initial(study.index, true)?;
    Ok((browser, status))
}
