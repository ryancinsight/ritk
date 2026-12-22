//! Ordered, budgeted batches for catalog discovery and strict series loading.

use std::path::Path;

use anyhow::{Context, Result};
use ritk_dicom::read_file_with_budget;

use crate::format::dicom::reader::DicomReadBudget;

// One task parses a file or decodes a plane. The default element threshold
// would serialize most CT studies. Browser builds have no worker pool.
#[cfg(not(target_arch = "wasm32"))]
type MemberPolicy = moirai::AdaptiveWithThreshold<2>;
#[cfg(target_arch = "wasm32")]
type MemberPolicy = moirai::Sequential;

/// Write disjoint frames directly into the destination. Only the borrowed
/// slice descriptors and lightweight ordered results cross worker boundaries.
pub(in crate::format::dicom) fn decode_planes<T: Send>(
    pixels: &mut [f32],
    frame_len: usize,
    decode: impl Fn(usize, &mut [f32]) -> Result<T> + Send + Sync,
) -> Vec<Result<T>> {
    let mut planes: Vec<_> = pixels.chunks_exact_mut(frame_len).collect();
    moirai::map_collect_mut_with::<MemberPolicy, _, _, _>(&mut planes, |i, plane| decode(i, plane))
}

/// Enforce the same actual-byte ceiling for streamed and parallel parsing,
/// even if a member grows between preflight and its bounded read.
fn read_member(path: &Path, budget: &DicomReadBudget, total: &mut usize) -> Result<Vec<u8>> {
    let bytes = read_file_with_budget(path, &budget.parser())
        .context("failed to read discovered DICOM member")?;
    *total = total
        .checked_add(bytes.len())
        .context("DICOM encoded byte total overflow")?;
    budget
        .checked_retained_bytes(*total)
        .context("DICOM catalog encoded bytes exceed budget")?;
    Ok(bytes)
}

/// Interactive discovery: only one encoded member is live. Notify the
/// observer before the next read, even for folders smaller than a batch.
pub(super) fn stream_members<P: AsRef<Path>, T>(
    paths: Vec<P>,
    budget: &DicomReadBudget,
    parse: impl Fn(&mut P, Vec<u8>) -> Result<Option<T>>,
    mut observe: impl FnMut(&T) -> Result<()>,
) -> Result<Vec<T>> {
    let mut total = 0;
    let mut output = Vec::new();
    output
        .try_reserve(paths.len())
        .context("failed to reserve DICOM member storage")?;
    for mut path in paths {
        let bytes = read_member(path.as_ref(), budget, &mut total)?;
        if let Some(item) = parse(&mut path, bytes)? {
            observe(&item)?;
            output.push(item);
        }
    }
    Ok(output)
}

/// Read on the caller thread to honor thread-local FileReadCancel. Parse in
/// parallel and consume results in source order, including the first error.
/// Catalog scans release each batch's pixel bytes before reading the next.
/// The strict loader transfers the buffers directly into DicomFile storage.
pub(super) fn parse_members<P, T>(
    paths: impl IntoIterator<Item = P>,
    budget: &DicomReadBudget,
    parse: impl Fn(&mut P, Vec<u8>) -> Result<Option<T>> + Send + Sync,
) -> Result<Vec<T>>
where
    P: AsRef<Path> + Send,
    T: Send,
{
    // Flush after 32 typical 512x512 16-bit planes or 64 smaller files.
    // A single large member may cross the target, subject to the parser cap.
    const TARGET_BYTES: usize = 16 * 1024 * 1024;
    const MAX_FILES: usize = 64;
    let mut paths = paths.into_iter();
    let mut total = 0usize;
    let mut batch = Vec::new();
    let mut output = Vec::new();
    loop {
        let start = total;
        for path in paths.by_ref().take(MAX_FILES) {
            let bytes = read_member(path.as_ref(), budget, &mut total)?;
            batch.push((path, bytes));
            if total - start >= TARGET_BYTES {
                break;
            }
        }
        if batch.is_empty() {
            return Ok(output);
        }
        let results = moirai::map_collect_mut_with::<MemberPolicy, _, _, _>(
            &mut batch,
            |_, (path, bytes)| parse(path, std::mem::take(bytes)),
        );
        output
            .try_reserve(results.len())
            .context("failed to reserve DICOM member storage")?;
        for result in results {
            if let Some(item) = result? {
                output.push(item);
            }
        }
        batch.clear();
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::{parse_members, DicomReadBudget, MemberPolicy};
    use moirai::ExecutionPolicy;

    #[test]
    fn file_and_plane_work_fans_out_below_the_voxel_threshold() {
        assert!(!MemberPolicy::parallelize(1));
        assert!(MemberPolicy::parallelize(2));
        assert!(MemberPolicy::parallelize(64));
    }

    #[test]
    fn byte_limit_is_cumulative_across_batches() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("member.dcm");
        std::fs::write(&path, [1_u8]).expect("write member");
        let budget = DicomReadBudget::try_new(ritk_dicom::ParseBudget::DEFAULT, 64, 64)
            .expect("valid limits");
        let error = parse_members(std::iter::repeat_n(&path, 65), &budget, |_, _| Ok(Some(())))
            .expect_err("the 65th byte exceeds the study limit");
        assert!(error.to_string().contains("encoded bytes exceed budget"));
    }
}
