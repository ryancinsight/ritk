//! Shared catalog and pixel admission. Moirai owns the queues and joins.
use super::SeriesCancellation;
use anyhow::Result;
use moirai::pipeline::{source, BlockingTask, PipelineError, SyncTask};
use std::{
    num::NonZeroUsize,
    path::{Path, PathBuf},
};

pub(super) fn check(token: &SeriesCancellation) -> Result<()> {
    anyhow::ensure!(!token.is_cancelled(), "DICOM series cancelled");
    Ok(())
}

/// Two read credits plus at most eight compute credits, including pending
/// ordered results. This is an item bound, not a codec scratch byte limit.
pub(super) fn run<'a, T: Send, U: Send>(
    paths: &'a [PathBuf],
    token: &SeriesCancellation,
    read: impl Fn(&'a Path) -> Result<T> + Sync,
    compute: impl Fn(T) -> Result<U> + Sync,
    mut emit: impl FnMut(usize, U) -> Result<()>,
) -> Result<()> {
    check(token)?;
    if paths.is_empty() {
        return Ok(());
    }
    if let [path] = paths {
        let result = (|| {
            let input = read(path)?;
            check(token)?;
            let value = compute(input)?;
            check(token)?;
            emit(0, value)?;
            check(token)
        })();
        if result.is_err() {
            token.cancel();
        }
        return result;
    }
    let io = NonZeroUsize::new(2).expect("positive read width");
    let cpu = NonZeroUsize::new(paths.len().min(8)).expect("nonempty series");
    source(paths)
        .with_cancellation(token)
        .workers(io)
        .stage(BlockingTask, io, |p| read(p.as_path()))
        .workers(cpu)
        .stage(SyncTask, cpu, compute)
        .ordered()
        .try_for_each(|(index, value)| emit(index, value))
        .map_err(|err| match err {
            PipelineError::Item { index, source } => {
                source.context(format!("DICOM member {index}"))
            }
            PipelineError::Cancelled => anyhow::anyhow!("DICOM series cancelled"),
            PipelineError::Executor(e) => anyhow::anyhow!("DICOM scheduler failure: {e:?}"),
        })
}
