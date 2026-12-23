//! One immutable export selection per worker. The UI consumes only the latest
//! counts. The worker owns the export transaction through verification or rollback.
use super::super::mask_preview::Preview;
use super::{AnonymizeOptions, Deidentification, ExportPolicy, NativeViewerSession, Path, PathBuf};
use crate::dicom::identifiers::IdentifierMasks;
use ritk_io::format::dicom::anonymize::{
    anonymize_dicom_selection_with_editor, CodedExportError, StudyAnonymizeReport, StudyClock,
    TextMaskReport,
};
use ritk_io::format::dicom::anonymize::{MaskFrame, MaskRect, TextMaskEditor};
use std::{
    ops::ControlFlow,
    sync::{mpsc, Weak},
    time::Duration,
};

struct Editor {
    state: Weak<Progress>,
    review: bool,
    receiver: mpsc::Receiver<Vec<MaskRect>>,
}
impl TextMaskEditor for Editor {
    fn select(
        &mut self,
        frame: MaskFrame<'_>,
        proposals: Vec<MaskRect>,
    ) -> anyhow::Result<ControlFlow<(), Vec<MaskRect>>> {
        let ControlFlow::Continue(regions) = IdentifierMasks.select(frame, proposals)? else {
            return Ok(ControlFlow::Break(()));
        };
        if !self.review {
            return Ok(ControlFlow::Continue(regions));
        }
        let Some(progress) = self.state.upgrade() else {
            return Ok(ControlFlow::Break(()));
        };
        *progress
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) =
            Some(Preview::new(frame, regions));
        // Bounded to one frame. Dropping the viewer disconnects the reply
        // channel. Periodically observe cancellation while waiting for input.
        while !progress.cancelled.load(Ordering::Acquire) {
            match self.receiver.recv_timeout(Duration::from_millis(50)) {
                Ok(edited) => return Ok(ControlFlow::Continue(edited)),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        Ok(ControlFlow::Break(()))
    }
}
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

type Completed = (
    StudyAnonymizeReport,
    TextMaskReport,
    Option<(StudyClock, usize)>,
);

#[derive(Default)]
struct Progress {
    pending: Mutex<Option<Preview>>,
    latest: Mutex<Option<TextMaskReport>>,
    cancelled: AtomicBool,
}

pub(in crate::presentation::native_session) struct MaskJob {
    reply: mpsc::Sender<Vec<MaskRect>>,
    progress: Arc<Progress>,
    handle: moirai::TaskHandle<Result<Completed, CodedExportError>>,
    output: PathBuf,
    level: Deidentification,
    replaced: bool,
}

impl MaskJob {
    pub(super) fn start(
        source: PathBuf,
        files: Vec<PathBuf>,
        output: &Path,
        level: Deidentification,
        review: bool,
    ) -> Self {
        let progress = Arc::new(Progress::default());
        let state = Arc::downgrade(&progress);
        let (reply, receiver) = mpsc::channel();
        let mut editor = Editor {
            state: state.clone(),
            review,
            receiver,
        };
        let target = output.to_owned();
        let handle = moirai::global().spawn_blocking(move || {
            let paths = files.iter().map(PathBuf::as_path).collect::<Vec<_>>();
            let notify = |report| {
                let Some(state) = state.upgrade() else {
                    return ControlFlow::Break(());
                };
                if state.cancelled.load(Ordering::Acquire) {
                    return ControlFlow::Break(());
                }
                *state
                    .latest
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(report);
                ControlFlow::Continue(())
            };
            match level.profile() {
                ExportPolicy::Coded(profile) => {
                    let (saved, counts) = profile.export_selection_report_with_editor(
                        &source,
                        &paths,
                        &target,
                        notify,
                        &mut editor,
                    )?;
                    Ok((
                        saved.export.output,
                        counts,
                        Some((saved.export.clock, saved.converted)),
                    ))
                }
                ExportPolicy::General(profile) => {
                    let options = AnonymizeOptions::with_fresh_salt(profile)
                        .map_err(|_| CodedExportError::Randomness)?;
                    let (written, counts) = anonymize_dicom_selection_with_editor(
                        &source,
                        &paths,
                        &target,
                        &options,
                        notify,
                        &mut editor,
                    )?;
                    Ok((written, counts, None))
                }
            }
        });
        Self {
            reply,
            progress,
            handle,
            output: output.to_owned(),
            level,
            replaced: false,
        }
    }
}

impl NativeViewerSession {
    pub(in crate::presentation::native_session) fn invalidate_export(&mut self) {
        self.window_chrome.preview = None;
        self.exported_copy = None;
        if let Some(job) = &mut self.mask_job {
            job.replaced = true;
            job.progress.cancelled.store(true, Ordering::Release);
        }
    }

    pub(in crate::presentation::native_session) fn cancel_masking(&mut self) -> bool {
        let Some(job) = self.mask_job.as_ref() else {
            return false;
        };
        self.window_chrome.preview = None;
        job.progress.cancelled.store(true, Ordering::Release);
        self.active_app_mut().status_message = "Cancelling text masking...".into();
        true
    }

    pub(in crate::presentation::native_session) fn finish_mask_review(&mut self, approve: bool) {
        if let Some(preview) = self.window_chrome.preview.take() {
            if approve
                && self
                    .mask_job
                    .as_ref()
                    .is_some_and(|job| job.reply.send(preview.regions).is_ok())
            {
                self.active_app_mut().status_message = "Scanning text | Esc cancels".into();
            } else {
                self.cancel_masking();
            }
        }
    }
    pub(in crate::presentation::native_session) fn poll_masking(&mut self) -> bool {
        let Some(job) = self.mask_job.as_ref() else {
            return false;
        };
        if !job.handle.is_finished() {
            let next = job
                .progress
                .latest
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take();
            if self.window_chrome.preview.is_some() {
                return false;
            }
            let pending = job
                .progress
                .pending
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take();
            if let Some(preview) = pending
                && !job.progress.cancelled.load(Ordering::Acquire)
            {
                self.show_mask_review(preview);
                return true;
            }
            if let Some(counts) = next
                && !job.progress.cancelled.load(Ordering::Acquire)
            {
                self.active_app_mut().status_message = format!(
                    "Scanning text | {} frames, {} regions | Esc cancels",
                    counts.frames, counts.regions
                );
                return true;
            }
            return false;
        }
        let Some(job) = self.mask_job.take() else {
            return false;
        };
        self.window_chrome.preview = None;
        let result = job.handle.join().and_then(Result::ok);
        if job.replaced && !matches!(result, None | Some(Err(CodedExportError::Cleanup))) {
            return false;
        }
        let message = match result {
            Some(Ok((written, masked, coded))) => {
                self.exported_copy = Some(job.output);
                let summary = super::super::export_profile::masked_status(job.level, masked);
                let detail = super::super::export_profile::export_detail(
                    written.instances_written,
                    written.presentations_omitted,
                    coded.map_or(0, |(_, converted)| converted),
                    "exported",
                );
                if let Some((clock, _)) = coded {
                    self.window_chrome
                        .subject_report(Some(clock), detail, Some(masked));
                    super::super::export_profile::clock_warning(clock)
                        .map_or(summary, str::to_owned)
                } else {
                    format!("{summary} | {detail}")
                }
            }
            Some(Err(error)) => {
                if matches!(job.level, Deidentification::Coded(_))
                    && error != CodedExportError::Cancelled
                {
                    self.window_chrome
                        .subject_report(None, error.to_string(), None);
                }
                error.to_string()
            }
            None => "Export incomplete. Files may remain. Do not share.".into(),
        };
        self.active_app_mut().status_message = message;
        true
    }
}
