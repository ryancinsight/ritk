//! A pending card belongs to its catalog. Appends preserve indices. Dropping
//! that catalog, cancelling, or choosing again retires the receiver before
//! the previous decode can install a volume in another workspace.
use super::super::{series::ensure_series_replacement, NativeViewerSession};
use crate::dicom::loader::load_volume_from_series_info;
use crate::dicom::study_open::{StudyOpen, StudyOpenStatus};
use crate::LoadedVolume;
use anyhow::{Context, Result};
use std::sync::Arc;

pub(in crate::presentation::native_session) struct Card {
    index: usize,
    worker: StudyOpen<LoadedVolume>,
}

impl Drop for Card {
    fn drop(&mut self) {
        self.worker.cancel();
    }
}

impl NativeViewerSession {
    pub(in crate::presentation::native_session) fn request_card(
        &mut self,
        index: usize,
    ) -> Result<bool> {
        let browser = self.series_browser.as_mut().context("no study catalog")?;
        let choice = browser.choice(index).context("series outside the study")?;
        ensure_series_replacement(&self.app)?;
        let info = Arc::clone(&choice.acquisition);
        self.app.status_message = format!(
            "Loading {} series ({} images)…",
            choice.modality, choice.image_count
        );
        browser.pending = Some(Card {
            index,
            worker: StudyOpen::start(move |_| load_volume_from_series_info(&info)),
        });
        Ok(true)
    }

    pub(in crate::presentation::native_session) fn cancel_card(&mut self) -> bool {
        let pending = self.series_browser.as_mut().and_then(|b| b.pending.take());
        if pending.is_some() {
            self.app.status_message = "Series loading cancelled.".into();
        }
        pending.is_some()
    }

    pub(in crate::presentation::native_session) fn poll_card(&mut self) -> bool {
        let Some(browser) = self.series_browser.as_mut() else {
            return false;
        };
        let Some(card) = browser.pending.as_mut() else {
            return false;
        };
        let index = card.index;
        let result = card.worker.poll();
        if matches!(result, StudyOpenStatus::Running) {
            return false;
        }
        browser.pending = None;
        match result {
            StudyOpenStatus::Ready(volume) => {
                // The user may edit the current image while decoding runs.
                if let Err(error) = ensure_series_replacement(&self.app) {
                    self.app.status_message = error.to_string();
                    return true;
                }
                let choice = &browser.choices[index];
                let status = format!(
                    "Loaded {} series ({} images).",
                    choice.modality, choice.image_count
                );
                browser.set_active(index);
                self.end_held_gestures();
                self.app.load_interactive(volume, status);
                self.primary_series_index = Some(index);
            }
            StudyOpenStatus::Failed(error) => {
                self.app.status_message = format!(
                    "Series could not be opened. The active image remains displayed. {error}"
                );
            }
            StudyOpenStatus::Cancelled => {
                self.app.status_message = "Series loading cancelled.".into()
            }
            StudyOpenStatus::Running => unreachable!("pending requests keep their receiver"),
        }
        true
    }
}
