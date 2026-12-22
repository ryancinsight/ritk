//! One immutable export selection per worker. The UI consumes only the latest
//! counts. The worker owns the export transaction through verification or rollback.
use super::{AnonymizeOptions, Deidentification, ExportPolicy, NativeViewerSession, Path, PathBuf};
use ritk_io::format::dicom::anonymize::{
    anonymize_dicom_selection_with_text_masking, CodedExportError, StudyAnonymizeReport,
    StudyClock, TextMaskReport,
};
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

type Completed = (StudyAnonymizeReport, TextMaskReport, Option<StudyClock>);

#[derive(Default)]
struct Progress {
    latest: Mutex<Option<TextMaskReport>>,
    cancelled: AtomicBool,
}

pub(in crate::presentation::native_session) struct MaskJob {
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
    ) -> Self {
        let progress = Arc::new(Progress::default());
        let state = Arc::downgrade(&progress);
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
                    let (saved, counts) = profile
                        .export_selection_with_text_masking(&source, &paths, &target, notify)?;
                    Ok((saved.output, counts, Some(saved.clock)))
                }
                ExportPolicy::General(profile) => {
                    let options = AnonymizeOptions::with_fresh_salt(profile)
                        .map_err(|_| CodedExportError::Randomness)?;
                    let (written, counts) = anonymize_dicom_selection_with_text_masking(
                        source, &paths, target, &options, notify,
                    )?;
                    Ok((written, counts, None))
                }
            }
        });
        Self {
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
        job.progress.cancelled.store(true, Ordering::Release);
        self.active_app_mut().status_message = "Cancelling text masking...".into();
        true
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
        let result = job.handle.join().and_then(Result::ok);
        if job.replaced && !matches!(result, None | Some(Err(CodedExportError::Cleanup))) {
            return false;
        }
        let message = match result {
            Some(Ok((written, masked, clock))) => {
                self.exported_copy = Some(job.output);
                let summary = super::super::export_profile::masked_status(job.level, masked);
                let detail = format!(
                    "{} images exported. {} presentations omitted.",
                    written.instances_written, written.presentations_omitted
                );
                if let Some(clock) = clock {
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
