//! Publish only complete acquisition sets. Frame ticks coalesce header
//! counters, never a catalog change or a terminal result.

use super::dialog::pick_folder;
use super::series_browser::SeriesBrowser;
use super::session::NativeViewerSession;
use crate::dicom::study_open::{
    stream::{Import, Progress, Update},
    StudyOpenStatus,
};
use anyhow::{ensure, Context, Result};
use std::path::PathBuf;

impl Progress {
    pub(super) fn summary(self) -> String {
        let (n, unit) = self.images();
        let unit = if n == 1 {
            unit.trim_end_matches('s')
        } else {
            unit
        };
        let suffix = if self.patients == 1 { "" } else { "s" };
        format!(
            "{n} {unit} · {} series · {} patient{suffix}",
            self.series, self.patients
        )
    }

    pub(super) fn scanning(self) -> String {
        let mut message = format!("Scanning · {}", self.summary());
        if self.series > 1 {
            let (current, unit) = self.current();
            let unit = if current == 1 {
                unit.trim_end_matches('s')
            } else {
                unit
            };
            message.push_str(&format!(" · Current series {current} {unit}"));
        }
        message
    }
}

pub(super) enum Change {
    None,
    Counts,
    Catalog,
}

pub(super) struct Job {
    import: Import,
    previously_incomplete: bool,
    installed: usize,
    progress: Progress,
}

impl NativeViewerSession {
    pub(super) fn begin_study_open(&mut self) -> Result<bool> {
        self.end_held_gestures();
        let Some(path) = pick_folder().context("show native study picker")? else {
            return Ok(false);
        };
        self.begin_study_open_path(path)?;
        Ok(true)
    }

    pub(super) fn begin_study_open_path(&mut self, path: PathBuf) -> Result<()> {
        self.begin_import(Import::start(path, false))
    }

    pub(super) fn begin_add_study_path(&mut self, path: PathBuf) -> Result<()> {
        let append = self.series_browser.is_some();
        self.begin_import(Import::start(path, append))
    }

    pub(super) fn begin_import(&mut self, import: Import) -> Result<()> {
        let append = import.append;
        ensure!(
            !append || self.series_browser.is_some(),
            "cannot append without a catalog"
        );
        if !append {
            self.cancel_card();
        }
        self.cancel_study_open();
        let previously_incomplete =
            append && self.series_browser.as_ref().is_some_and(|b| b.incomplete);
        self.import = Some(Box::new(Job {
            import,
            previously_incomplete,
            installed: 0,
            progress: Progress::default(),
        }));
        self.window_chrome.progress = Some(Progress::default());
        Ok(())
    }

    pub(super) fn cancel_study_open(&mut self) -> bool {
        let Some(job) = self.import.take() else {
            return false;
        };
        self.window_chrome.progress = None;
        self.active_app_mut().status_message = if job.installed == 0 {
            "Study opening cancelled.".to_owned()
        } else {
            format!(
                "Incomplete import. Cancelled after {} series.",
                job.installed
            )
        };
        true
    }

    /// Counter changes do not invalidate volume pixels. Use the same status
    /// renderer as a full frame and let Métis present just its rectangle.
    pub(super) fn refresh_import_status(&mut self) -> Result<bool> {
        if self.patient_tab.is_some() {
            return Ok(false);
        }
        let app = if self.workspace_layout.is_grid() && self.active_panel > 0 {
            self.compare_panels
                .get(self.active_panel - 1)
                .map_or(&self.app, |panel| &panel.app)
        } else {
            &self.app
        };
        self.status_damage = self.window_chrome.refresh_progress(
            &mut self.framebuffer,
            app,
            self.workspace_layout,
            self.active_panel,
        )?;
        if self.status_damage.is_some() {
            self.observation
                .frame_generations
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(self.status_damage.is_some())
    }

    pub(super) fn publish_study_open(&mut self) -> Change {
        let Some(mut job) = self.import.take() else {
            return Change::None;
        };
        // Poll the terminal signal *before* draining. A completed worker can
        // no longer enqueue anything, so the last acquisition cannot be lost.
        let status = job.import.worker.poll();
        self.accept_import(job, status)
    }

    #[cfg(test)]
    pub(super) fn wait_for_study_open(&mut self) {
        if let Some(mut job) = self.import.take() {
            let status = job.import.worker.wait();
            assert!(
                !matches!(status, StudyOpenStatus::Running),
                "study timed out"
            );
            self.accept_import(job, status);
        }
    }

    fn accept_import(&mut self, mut job: Box<Job>, status: StudyOpenStatus<()>) -> Change {
        let changed = job
            .import
            .take()
            .and_then(|update| self.install_update(&mut job, update));
        let status = match changed {
            Err(error) => StudyOpenStatus::Failed(error.to_string()),
            Ok(repaint) if matches!(status, StudyOpenStatus::Running) => {
                self.window_chrome.progress = Some(job.progress);
                self.import = Some(job);
                return repaint;
            }
            Ok(_) => status,
        };
        self.window_chrome.progress = None;
        let message = match status {
            StudyOpenStatus::Ready(()) => {
                if let Some(browser) = self.series_browser.as_mut() {
                    browser.incomplete = job.previously_incomplete;
                }
                let summary = job.progress.summary();
                if job.import.append && job.installed == 0 {
                    "That study is already in the catalog.".to_owned()
                } else if job.import.append {
                    format!("Added {} series. Scanned {summary}.", job.installed)
                } else {
                    format!("{summary}. {}", self.active_app().status_message)
                }
            }
            StudyOpenStatus::Failed(reason) => {
                if job.installed > 0 {
                    format!("Incomplete import. Kept {} series. {reason}", job.installed)
                } else if job.import.append {
                    format!("Could not add study: {reason}")
                } else {
                    format!("Could not open study: {reason}")
                }
            }
            StudyOpenStatus::Cancelled => "Study opening cancelled.".into(),
            StudyOpenStatus::Running => unreachable!("running jobs remain installed"),
        };
        self.active_app_mut().status_message = message;
        Change::Catalog
    }

    fn install_update(&mut self, job: &mut Job, update: Update) -> Result<Change> {
        let mut repaint = Change::None;
        if let Some(progress) = update.progress {
            if job.progress != progress {
                repaint = Change::Counts;
            }
            job.progress = progress;
        }
        if let Some(study) = update.first {
            let selected = study
                .catalog
                .iter_series()
                .nth(study.index)
                .context("decoded acquisition missing from catalog")?;
            let mut browser =
                SeriesBrowser::from_tree_keeping(&study.catalog, Some(&selected.acquisition))?;
            ensure!(
                browser.active_index() == study.index,
                "decoded acquisition mismatch"
            );
            if study.index > 0 {
                // Earlier unreadable sets may share the selected patient's ID.
                browser.number_rows();
            }
            let status = browser.select_initial(study.index, true)?;
            browser.incomplete = true;
            job.installed = browser.len();
            self.end_held_gestures();
            self.window_chrome.replace_catalog();
            self.install_catalog(browser);
            self.app.load_interactive(study.volume, status);
            self.study_root = Some(study.path);
            self.exported_copy = None;
            repaint = Change::Catalog;
        }
        if !update.added.is_empty() {
            let browser = self
                .series_browser
                .as_mut()
                .context("study catalog was closed")?;
            let added = browser.append(update.added, job.import.append)?;
            if added > 0 {
                browser.incomplete = true;
                job.installed += added;
                self.window_chrome
                    .extend_catalog(browser, browser.len() - added)?;
                repaint = Change::Catalog;
            }
        }
        Ok(repaint)
    }
}
