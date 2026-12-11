//! Initial study discovery off the caller thread.
//!
//! The folder scan can outlive the call that started it. Cancellation is
//! checked before the scan and again before the tree is published, so a
//! caller that has moved on never installs a stale catalog. The scan itself
//! still runs to completion; the UI thread does not wait for it.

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
        match self.receiver.try_recv() {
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
            Ok(Err(error)) if error.to_string().contains("cancelled") => {
                self.published = true;
                StudyOpenStatus::Cancelled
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

#[cfg(test)]
mod tests {
    use super::{start_study_catalog, StudyOpen, StudyOpenStatus};
    use anyhow::bail;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn start_returns_while_discovery_is_still_running() {
        let entered = Arc::new(AtomicBool::new(false));
        let entered_flag = Arc::clone(&entered);
        let mut job = StudyOpen::<()>::start(move |cancel: &AtomicBool| {
            entered_flag.store(true, Ordering::Release);
            while !cancel.load(Ordering::Acquire) {
                thread::yield_now();
            }
            bail!("study open cancelled");
        });
        while !entered.load(Ordering::Acquire) {
            thread::yield_now();
        }
        assert!(matches!(job.poll(), StudyOpenStatus::Running));
        job.cancel();
        let status = wait(&mut job);
        assert!(matches!(status, StudyOpenStatus::Cancelled));
    }

    #[test]
    fn a_finished_catalog_is_published_once() {
        let mut job = StudyOpen::start(|_cancel| Ok(7_u32));
        let status = wait(&mut job);
        assert!(matches!(status, StudyOpenStatus::Ready(7)));
        assert!(matches!(job.poll(), StudyOpenStatus::Failed(_)));
    }

    #[test]
    fn an_empty_directory_scan_finishes_without_blocking_the_caller() {
        let root = tempfile::tempdir().expect("study root");
        let mut job = start_study_catalog(root.path().to_path_buf());
        let status = wait(&mut job);
        match status {
            StudyOpenStatus::Ready(tree) => assert_eq!(tree.total_series(), 0),
            other => panic!("empty directory should publish a catalog, got {other:?}"),
        }
    }

    fn wait<T: Send + 'static>(job: &mut StudyOpen<T>) -> StudyOpenStatus<T> {
        for _ in 0..1_000_000 {
            match job.poll() {
                StudyOpenStatus::Running => thread::yield_now(),
                status => return status,
            }
        }
        StudyOpenStatus::Running
    }
}
