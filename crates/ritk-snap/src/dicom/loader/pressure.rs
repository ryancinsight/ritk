//! Bound simultaneous disk decode scratch without holding a lock during I/O,
//! waiting on the event loop, or blocking discovery callbacks.
use anyhow::{ensure, Result};
use ritk_io::format::FileReadCancel;
use std::path::PathBuf;
use std::sync::{Condvar, Mutex};
use std::time::Duration;

struct Gate {
    occupied: Mutex<bool>,
    available: Condvar,
}

static LARGE: Gate = Gate::new();

#[must_use = "keep the permit until the disk decode completes"]
pub(crate) struct Permit<'a>(&'a Gate);

impl Gate {
    const fn new() -> Self {
        Self {
            occupied: Mutex::new(false),
            available: Condvar::new(),
        }
    }

    fn acquire(&self) -> Result<Permit<'_>> {
        self.acquire_observed(|| {})
    }

    fn acquire_observed(&self, waiting: impl FnOnce()) -> Result<Permit<'_>> {
        let mut occupied = self
            .occupied
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *occupied {
            waiting();
        }
        loop {
            ensure!(!FileReadCancel::is_cancelled(), "DICOM read cancelled");
            if !*occupied {
                *occupied = true;
                return Ok(Permit(self));
            }
            // Cancellation need not wait for the current decoder to finish.
            (occupied, _) = self
                .available
                .wait_timeout(occupied, Duration::from_millis(20))
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        *self
            .0
            .occupied
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = false;
        self.0.available.notify_one();
    }
}

/// Treat unknown directory and workspace sizes as large studies.
/// This is scheduling only. Handle-based limits and identity checks still apply.
pub(crate) fn unmeasured() -> Result<Permit<'static>> {
    LARGE.acquire()
}

pub(crate) fn selected(paths: &[PathBuf]) -> Result<Option<Permit<'static>>> {
    // Avoid a redundant full pass of filesystem queries for long stacks.
    if paths.len() < 128 {
        let mut remaining =
            u64::try_from(ritk_io::DicomReadBudget::DEFAULT.parser().max_alloc_bytes)?;
        for path in paths {
            let Some(rest) = std::fs::symlink_metadata(path)
                .ok()
                .filter(|meta| meta.is_file())
                .and_then(|meta| remaining.checked_sub(meta.len()))
            else {
                return unmeasured().map(Some);
            };
            remaining = rest;
        }
        return Ok(None);
    }
    unmeasured().map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    };

    #[test]
    fn small_files_bypass_the_permit_until_their_sum_exceeds_the_default() -> Result<()> {
        let input = tempfile::NamedTempFile::new()?;
        let path = input.path().to_owned();
        let half = u64::try_from(ritk_io::DicomReadBudget::DEFAULT.parser().max_alloc_bytes)? / 2;
        input.as_file().set_len(half)?;
        assert!(selected(&[path.clone(), path.clone()])?.is_none());
        input.as_file().set_len(half + 1)?;
        assert!(selected(&[path.clone(), path])?.is_some());
        Ok(())
    }

    #[test]
    fn waiting_import_can_cancel_before_the_owner_releases() -> Result<()> {
        let gate = Gate::new();
        let held = gate.acquire()?;
        let flag = Arc::new(AtomicBool::new(false));
        let (ready, started) = mpsc::channel();
        let (done, stopped) = mpsc::channel();
        std::thread::scope(|scope| -> Result<()> {
            scope.spawn(|| {
                let _cancel = FileReadCancel::install(Arc::clone(&flag));
                let result = gate.acquire_observed(|| ready.send(()).expect("signal contender"));
                done.send(result.is_err()).expect("report cancellation");
            });
            started.recv_timeout(Duration::from_secs(5))?;
            flag.store(true, Ordering::Release);
            let result = stopped.recv_timeout(Duration::from_secs(5));
            drop(held);
            assert!(result?);
            Ok(())
        })?;
        let _retry = gate.acquire()?;
        Ok(())
    }
}
