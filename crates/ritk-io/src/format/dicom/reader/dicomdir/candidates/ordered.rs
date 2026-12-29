//! Overlap the Windows cost of opening cold files without fetching a single
//! byte of a later header. Keep cancellation, parser limits and all callbacks
//! on the caller. No worker can publish an image or retain an encoded plane.
use super::{open_candidate, Candidate};
use anyhow::{Context, Result};
use std::path::PathBuf;
use std::sync::mpsc::sync_channel;
use std::thread;

/// Each worker has at most one outstanding open. Before accepting result i,
/// lane i mod width owns i. Its next assignment can only be i + width, so
/// output order is independent of scheduling. Dropping the queues on any
/// visitor error ends the workers after at most the current open in each.
/// The scope joins them before the caller can start another file set.
pub(super) fn visit(
    paths: Vec<PathBuf>,
    parallelism: std::num::NonZeroUsize,
    mut accept: impl FnMut(PathBuf) -> Result<()>,
) -> Result<()> {
    let count = paths.len();
    let width = parallelism.get().min(count);
    thread::scope(|scope| {
        let mut lanes = Vec::with_capacity(width);
        let mut paths = paths.into_iter();
        for first in paths.by_ref().take(width) {
            let (assign, requests) = sync_channel(1);
            let (publish, replies) = sync_channel::<Result<Candidate>>(1);
            thread::Builder::new()
                .spawn_scoped(scope, move || {
                    for path in requests {
                        if publish.send(open_candidate(path, true, None)).is_err() {
                            break;
                        }
                    }
                })
                .context("failed to start a DICOM file opener")?;
            assign.send(first).context("DICOM file opener stopped")?;
            lanes.push((assign, replies));
        }
        for i in 0..count {
            let (assign, replies) = &lanes[i % width];
            let candidate = replies.recv().context("DICOM file opener stopped")??;
            if let Some(path) = paths.next() {
                assign.send(path).context("DICOM file opener stopped")?;
            }
            if let Some(path) = candidate.probe()? {
                accept(path)?;
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests;
