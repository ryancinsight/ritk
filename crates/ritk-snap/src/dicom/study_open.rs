//! Initial study discovery and first-readable decode off the caller thread.
//!
//! A scan or a decode already in progress can finish after cancellation, but
//! cancelled results never publish. The UI does not wait for them.

use crate::dicom::loader::scan_folder_for_series;
use crate::dicom::series_tree::SeriesTree;
use anyhow::{bail, Result};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::Arc;
use std::thread;

/// What the caller can observe without waiting.
#[derive(Debug)]
pub enum StudyOpenStatus<T> {
    /// The worker has not published yet.
    Running,
    /// Discovery finished and was not cancelled.
    Ready(T),
    /// Discovery failed.
    Failed(String),
    /// The caller cancelled before the result was accepted.
    Cancelled,
}

/// One folder scan running on a worker thread.
pub struct StudyOpen<T> {
    cancel: Arc<AtomicBool>,
    receiver: Receiver<Result<T>>,
    published: bool,
}

impl<T: Send + 'static> StudyOpen<T> {
    /// Start `work` and return before it finishes.
    ///
    /// `work` must stop promptly once `cancel` is set, or the result is
    /// discarded when it does return.
    pub fn start<F>(work: F) -> Self
    where
        F: FnOnce(&AtomicBool) -> Result<T> + Send + 'static,
    {
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&cancel);
        let (sender, receiver) = mpsc::channel();
        thread::spawn(move || {
            let _reads = ritk_io::format::FileReadCancel::install(Arc::clone(&flag));
            let outcome = if flag.load(Ordering::Acquire) {
                Err(anyhow::anyhow!("study open cancelled"))
            } else {
                work(&flag)
            };
            let _ = sender.send(outcome);
        });
        Self {
            cancel,
            receiver,
            published: false,
        }
    }

    /// Ask the worker to abandon its result.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Release);
    }

    /// Take a finished result, or report that the worker is still running.
    pub fn poll(&mut self) -> StudyOpenStatus<T> {
        if self.published {
            return StudyOpenStatus::Failed("study open result was already taken".to_owned());
        }
        let received = self.receiver.try_recv();
        self.interpret(received)
    }

    #[cfg(test)]
    pub(crate) fn wait(&mut self) -> StudyOpenStatus<T> {
        use std::sync::mpsc::RecvTimeoutError;
        use std::time::Duration;
        let received = self
            .receiver
            .recv_timeout(Duration::from_secs(10))
            .map_err(|error| match error {
                RecvTimeoutError::Timeout => TryRecvError::Empty,
                RecvTimeoutError::Disconnected => TryRecvError::Disconnected,
            });
        self.interpret(received)
    }

    fn interpret(&mut self, received: Result<Result<T>, TryRecvError>) -> StudyOpenStatus<T> {
        match received {
            Err(TryRecvError::Empty) => StudyOpenStatus::Running,
            Err(TryRecvError::Disconnected) => {
                self.published = true;
                StudyOpenStatus::Failed("study open worker stopped before publishing".to_owned())
            }
            Ok(_) if self.cancel.load(Ordering::Acquire) => {
                self.published = true;
                StudyOpenStatus::Cancelled
            }
            Ok(Ok(value)) => {
                self.published = true;
                StudyOpenStatus::Ready(value)
            }
            Ok(Err(error)) => {
                self.published = true;
                StudyOpenStatus::Failed(error.to_string())
            }
        }
    }
}

/// Scan `path` on a worker. A cancel before or after the scan drops the tree.
pub fn start_study_catalog(path: PathBuf) -> StudyOpen<SeriesTree<'static>> {
    StudyOpen::start(move |cancel| {
        if cancel.load(Ordering::Acquire) {
            bail!("study open cancelled");
        }
        let tree = scan_folder_for_series(&path)?;
        if cancel.load(Ordering::Acquire) {
            bail!("study open cancelled");
        }
        Ok(tree)
    })
}

/// Unpublished study including a volume already decoded from its exact catalog.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct PreparedStudy {
    pub(crate) path: PathBuf,
    pub(crate) catalog: SeriesTree<'static>,
    pub(crate) index: usize,
    pub(crate) volume: crate::LoadedVolume,
}

/// Run discovery and the ranked first-readable selection as a single job.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn start_prepared_study(path: PathBuf) -> StudyOpen<PreparedStudy> {
    StudyOpen::start(move |cancel| {
        let catalog = scan_folder_for_series(&path)?;
        if catalog.total_series() == 0 {
            bail!("no DICOM series were found");
        }
        let mut choices = catalog.iter_series();
        let (index, volume) = crate::dicom::loader::initial::first_readable_while(
            catalog.total_series(),
            move |_| {
                let item = choices
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("study series missing from catalog"))?;
                crate::dicom::loader::load_volume_from_series_info(&item.acquisition)
            },
            || !cancel.load(Ordering::Acquire),
        )?;
        Ok(PreparedStudy {
            path,
            catalog,
            index,
            volume,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::{start_prepared_study, start_study_catalog, StudyOpen, StudyOpenStatus};
    use crate::dicom::loader::tests::fixtures;
    use std::sync::mpsc;
    use std::time::Duration;

    #[test]
    fn start_returns_while_discovery_is_still_running() {
        let (entered, observed) = mpsc::sync_channel(0);
        let (release, resume) = mpsc::sync_channel(0);
        let mut job = StudyOpen::start(move |_| {
            entered.send(())?;
            resume.recv_timeout(Duration::from_secs(10))?;
            Ok("completed after cancellation")
        });
        observed
            .recv_timeout(Duration::from_secs(10))
            .expect("worker starts");
        assert!(matches!(job.poll(), StudyOpenStatus::Running));
        job.cancel();
        release.send(()).expect("release cancelled worker");
        assert!(matches!(job.wait(), StudyOpenStatus::Cancelled));
    }

    #[test]
    fn a_finished_catalog_is_published_once() {
        let mut job = StudyOpen::start(|_cancel| Ok(7_u32));
        let status = job.wait();
        assert!(matches!(status, StudyOpenStatus::Ready(7)));
        assert!(matches!(job.poll(), StudyOpenStatus::Failed(_)));
    }

    #[test]
    fn an_empty_directory_scan_finishes_without_blocking_the_caller() {
        let root = tempfile::tempdir().expect("study root");
        let mut job = start_study_catalog(root.path().to_path_buf());
        let status = job.wait();
        match status {
            StudyOpenStatus::Ready(tree) => assert_eq!(tree.total_series(), 0),
            other => panic!("empty directory should publish a catalog, got {other:?}"),
        }
    }

    #[test]
    fn async_preparation_uses_later_readable_part10_acquisition() {
        let root = tempfile::tempdir().expect("study directory");
        fixtures::grayscale::write_grayscale_presentation(root.path(), "MONOCHROME3", None)
            .expect("discovery-readable but not displayable acquisition");
        fixtures::write_study(root.path(), "CT", fixtures::SERIES_UID, &fixtures::SAMPLES)
            .expect("later readable acquisition");

        // The original async entry returned only a catalog. Its row zero
        // fails decode, so choosing row zero was not equivalent to startup.
        let mut scan = start_study_catalog(root.path().into());
        let StudyOpenStatus::Ready(tree) = scan.wait() else {
            panic!("scan completes");
        };
        let first = tree.iter_series().next().expect("first ranked acquisition");
        let failure = crate::dicom::loader::load_volume_from_series_info(&first.acquisition)
            .expect_err("row zero cannot publish pixels");
        assert!(
            format!("{failure:#}").contains("MONOCHROME3"),
            "{failure:#}"
        );

        let mut open = start_prepared_study(root.path().into());
        let StudyOpenStatus::Ready(study) = open.wait() else {
            panic!("decoded study completes");
        };
        assert_eq!(study.path, root.path());
        assert_eq!(study.index, 1);
        assert_eq!(study.catalog.total_series(), 2);
        assert_eq!(
            study.volume.data.as_slice(),
            fixtures::displayed_samples(&fixtures::SAMPLES)
        );
    }

    #[test]
    fn async_preparation_publishes_no_catalog_when_every_decode_fails() {
        let root = tempfile::tempdir().expect("study directory");
        fixtures::grayscale::write_grayscale_presentation(root.path(), "MONOCHROME3", None)
            .expect("discovery-readable but not displayable acquisition");
        let mut open = start_prepared_study(root.path().into());
        let StudyOpenStatus::Failed(diagnostic) = open.wait() else {
            panic!("decode refusal completes");
        };
        assert_eq!(
            diagnostic,
            "no series in the selected study could be opened"
        );
    }
}
